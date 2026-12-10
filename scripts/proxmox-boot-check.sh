#!/usr/bin/env bash
# Proxmox KVM boot gate (PRD section 14.1):
# Builds Nixless firmware + ISO, deploys to a Proxmox host, boots each requested
# firmware path (seabios, ovmf, nixless-fw, virtio-blk), captures COM1 serial logs
# to bootlogs/<hash>-proxmox-<mode>.log, verifies /health + /v1/completions,
# checks zero PANIC/FATAL lines, and measures post-request idle CPU (< 2% of 1 core).
#
# Usage:
#   PROXMOX_HOST=<ssh-host> VM_ID=901 VM_IP=<guest-ip> \
#     STORAGE_DIR=/path/on/host ISO_STORAGE=local ISO_DIR=/var/lib/vz/template/iso \
#     scripts/proxmox-boot-check.sh [seabios ovmf nixless-fw virtio-blk]
set -euo pipefail
cd "$(dirname "$0")/.."

PROXMOX_HOST="${PROXMOX_HOST:-}"
VM_ID="${VM_ID:-901}"
VM_IP="${VM_IP:-}"
PEER_VM_ID="${PEER_VM_ID:-}"
STORAGE_DIR="${STORAGE_DIR:-/var/lib/vz/nixless}"
ISO_STORAGE="${ISO_STORAGE:-local}"
ISO_DIR="${ISO_DIR:-/var/lib/vz/template/iso}"
MODEL_LOCAL="${MODEL_LOCAL:-models/qwen3-0.6b-q8_0.gguf}"
MODEL_REMOTE="${MODEL_REMOTE:-$STORAGE_DIR/models/$(basename "$MODEL_LOCAL")}"
OVMF_CODE="${OVMF_CODE:-/usr/share/pve-edk2-firmware/OVMF_CODE_4M.fd}"
OVMF_VARS="${OVMF_VARS:-/usr/share/pve-edk2-firmware/OVMF_VARS_4M.fd}"
IDLE_SECS="${IDLE_SECS:-60}"
BOOT_TIMEOUT="${BOOT_TIMEOUT:-45}"
LOG_DIR="${BOOT_LOG_DIR:-bootlogs}"

if [ -z "$PROXMOX_HOST" ] || [ -z "$VM_IP" ]; then
    echo "Usage: PROXMOX_HOST=<ssh-host> VM_ID=<id> VM_IP=<ip> $0 [seabios ovmf nixless-fw virtio-blk]" >&2
    exit 2
fi

[ $# -gt 0 ] || set -- seabios ovmf nixless-fw
MODES=("$@")

export ZIG_LOCAL_CACHE_DIR="${ZIG_LOCAL_CACHE_DIR:-$HOME/.cache/nixless-zig/local}"
export ZIG_GLOBAL_CACHE_DIR="${ZIG_GLOBAL_CACHE_DIR:-$HOME/.cache/nixless-zig/global}"

SHORTHASH=$(git rev-parse --short HEAD 2>/dev/null || echo "nogit")
mkdir -p "$LOG_DIR"

echo "==> Building firmware and kernel (commit $SHORTHASH)..."
nice -n 10 zig build firmware >/dev/null

NEED_MODEL_ISO=0
NEED_NOMODEL_ISO=0
for m in "${MODES[@]}"; do
    case "$m" in
        seabios|ovmf) NEED_MODEL_ISO=1 ;;
        virtio-blk) NEED_NOMODEL_ISO=1 ;;
        nixless-fw) ;;
        *) echo "Unknown mode: $m" >&2; exit 2 ;;
    esac
done

TMPD=$(mktemp -d)
trap 'rm -rf "$TMPD"' EXIT

ISO_NAME="nixless-gate-${SHORTHASH}.iso"
NOMODEL_ISO_NAME="nixless-nomodel-${SHORTHASH}.iso"

if [ "$NEED_MODEL_ISO" = 1 ]; then
    [ -r "$MODEL_LOCAL" ] || { echo "Missing local model: $MODEL_LOCAL" >&2; exit 2; }
    echo "==> Building GRUB ISO with $MODEL_LOCAL..."
    nice -n 10 zig build iso -Dmodel="$MODEL_LOCAL" -p "$TMPD/iso-model" >/dev/null
    scp -q "$TMPD/iso-model/nixless.iso" "${PROXMOX_HOST}:${ISO_DIR}/${ISO_NAME}"
fi
if [ "$NEED_NOMODEL_ISO" = 1 ]; then
    echo "==> Building model-less GRUB ISO for virtio-blk..."
    nice -n 10 zig build iso -Dmodel=none -p "$TMPD/iso-none" >/dev/null
    scp -q "$TMPD/iso-none/nixless.iso" "${PROXMOX_HOST}:${ISO_DIR}/${NOMODEL_ISO_NAME}"
fi

echo "==> Staging kernel and nixless-fw on $PROXMOX_HOST:$STORAGE_DIR..."
ssh "$PROXMOX_HOST" "mkdir -p '$STORAGE_DIR'"
scp -q zig-out/bin/nixless.elf zig-out/bin/nixless-fw.bin "${PROXMOX_HOST}:${STORAGE_DIR}/"

# Run remote harness and pull logs back.
REMOTE_LOG_DIR="/tmp/nixless-gate-${SHORTHASH}"
ssh "$PROXMOX_HOST" "bash -s" -- \
    "$VM_ID" "$VM_IP" "$PEER_VM_ID" "$STORAGE_DIR" "$ISO_STORAGE" \
    "$ISO_NAME" "$NOMODEL_ISO_NAME" "$MODEL_REMOTE" "$OVMF_CODE" "$OVMF_VARS" \
    "$IDLE_SECS" "$BOOT_TIMEOUT" "$REMOTE_LOG_DIR" "${MODES[@]}" <<'REMOTE_EOF'
set -euo pipefail
VM_ID="$1"; VM_IP="$2"; PEER_VM_ID="$3"; STORAGE_DIR="$4"; ISO_STORAGE="$5"
ISO_NAME="$6"; NOMODEL_ISO_NAME="$7"; MODEL_REMOTE="$8"; OVMF_CODE="$9"; OVMF_VARS="${10}"
IDLE_SECS="${11}"; BOOT_TIMEOUT="${12}"; REMOTE_LOG_DIR="${13}"
shift 13
MODES=("$@")

ORIG_IDE2=$(qm config "$VM_ID" | awk '/^ide2:/ {print $2}')
SOC_PID=0

cleanup() {
    [ "$SOC_PID" -gt 0 ] && kill "$SOC_PID" 2>/dev/null || true
    qm stop "$VM_ID" --skiplock 1 >/dev/null 2>&1 || true
    qm set "$VM_ID" --delete args >/dev/null 2>&1 || true
    [ -n "${ORIG_IDE2:-}" ] && qm set "$VM_ID" --ide2 "$ORIG_IDE2" >/dev/null 2>&1 || true
    rm -f "/tmp/nixless-ovmf-vars-${VM_ID}.fd" "/tmp/nixless-vblk-${VM_ID}.raw"
}
trap cleanup EXIT

if [ -n "$PEER_VM_ID" ]; then
    qm status "$PEER_VM_ID" | grep -q stopped || { echo "FAIL: peer VM $PEER_VM_ID is running!" >&2; exit 1; }
fi
qm stop "$VM_ID" --skiplock 1 >/dev/null 2>&1 || true
sleep 1
mkdir -p "$REMOTE_LOG_DIR"

measure_idle_cpu() {
    local secs="$1"
    local qpid
    qpid=$(cat "/var/run/qemu-server/${VM_ID}.pid")
    local hz
    hz=$(getconf CLK_TCK)
    local t1 t2
    t1=$(awk '{print $14+$15}' "/proc/$qpid/stat")
    sleep "$secs"
    t2=$(awk '{print $14+$15}' "/proc/$qpid/stat")
    awk -v d="$((t2 - t1))" -v hz="$hz" -v s="$secs" 'BEGIN { printf "%.3f", (d / hz) / s * 100.0 }'
}

fail=0
for mode in "${MODES[@]}"; do
    log="$REMOTE_LOG_DIR/${mode}.log"
    : > "$log"
    qm set "$VM_ID" --delete args >/dev/null 2>&1 || true
    case "$mode" in
        seabios)
            qm set "$VM_ID" --ide2 "${ISO_STORAGE}:iso/${ISO_NAME},media=cdrom" >/dev/null
            ;;
        ovmf)
            qm set "$VM_ID" --ide2 "${ISO_STORAGE}:iso/${ISO_NAME},media=cdrom" >/dev/null
            cp "$OVMF_VARS" "/tmp/nixless-ovmf-vars-${VM_ID}.fd"
            qm set "$VM_ID" --args "-drive if=pflash,unit=0,format=raw,readonly=on,file=${OVMF_CODE} -drive if=pflash,unit=1,format=raw,file=/tmp/nixless-ovmf-vars-${VM_ID}.fd" >/dev/null
            ;;
        nixless-fw)
            qm set "$VM_ID" --args "-bios ${STORAGE_DIR}/nixless-fw.bin -fw_cfg name=opt/nixless/kernel,file=${STORAGE_DIR}/nixless.elf -fw_cfg name=opt/nixless/model,file=${MODEL_REMOTE}" >/dev/null
            ;;
        virtio-blk)
            qm set "$VM_ID" --ide2 "${ISO_STORAGE}:iso/${NOMODEL_ISO_NAME},media=cdrom" >/dev/null
            cp "$MODEL_REMOTE" "/tmp/nixless-vblk-${VM_ID}.raw"
            sz=$(stat -c%s "/tmp/nixless-vblk-${VM_ID}.raw")
            pad=$(( (sz + 511) / 512 * 512 ))
            truncate -s "$pad" "/tmp/nixless-vblk-${VM_ID}.raw"
            qm set "$VM_ID" --args "-drive file=/tmp/nixless-vblk-${VM_ID}.raw,format=raw,readonly=on,if=none,id=m0 -device virtio-blk-pci,drive=m0,disable-legacy=on" >/dev/null
            ;;
    esac

    echo "==> [$mode] Starting VM $VM_ID..."
    qm start "$VM_ID" >/dev/null
    socat -u "UNIX-CONNECT:/var/run/qemu-server/${VM_ID}.serial0" "OPEN:${log},creat,trunc" >/dev/null 2>&1 &
    SOC_PID=$!

    ok=0
    for _ in $(seq 1 $((BOOT_TIMEOUT * 2))); do
        if curl -sf --max-time 1 "http://${VM_IP}:8080/health" > "$REMOTE_LOG_DIR/${mode}.health" 2>/dev/null; then
            ok=1
            break
        fi
        sleep 0.5
    done

    if [ "$ok" != 1 ]; then
        echo "FAIL [$mode]: /health timed out after ${BOOT_TIMEOUT}s"
        tail -n 30 "$log" || true
        kill "$SOC_PID" 2>/dev/null || true; SOC_PID=0
        qm stop "$VM_ID" >/dev/null 2>&1 || true; sleep 1
        fail=1
        continue
    fi

    health=$(cat "$REMOTE_LOG_DIR/${mode}.health")
    comp=$(curl -sf --max-time 30 -X POST "http://${VM_IP}:8080/v1/completions" \
        -H 'Content-Type: application/json' \
        -d '{"prompt":"The capital of France is","max_tokens":16,"temperature":0}' || echo "ERR")
    idle_pct=$(measure_idle_cpu "$IDLE_SECS")

    kill "$SOC_PID" 2>/dev/null || true; SOC_PID=0
    qm stop "$VM_ID" >/dev/null 2>&1 || true
    sleep 1

    # Verify checkpoints and zero PANIC/FATAL
    mode_ok=1
    if grep -qE 'PANIC|FATAL' "$log"; then
        echo "FAIL [$mode]: PANIC/FATAL in serial log"
        mode_ok=0
    fi
    for pat in 'nixless .* booting' 'pmm: ' 'vmm: direct map ok' 'acpi: ' 'tsc: ' 'simd:' 'gguf: v3' 'lapic: ' 'timer: one-shot fired' 'smp: .* cores online' 'engine: .* ready' 'nixless ready'; do
        if ! grep -qE "$pat" "$log"; then
            echo "FAIL [$mode]: missing serial checkpoint '$pat'"
            mode_ok=0
        fi
    done
    if [ "$mode" = "virtio-blk" ] && ! grep -q 'virtio-blk: read' "$log"; then
        echo "FAIL [$mode]: missing virtio-blk read log"
        mode_ok=0
    fi
    if ! echo "$health" | grep -q '"status":"ok"'; then
        echo "FAIL [$mode]: bad /health: $health"
        mode_ok=0
    fi
    if ! echo "$comp" | grep -q '"choices":'; then
        echo "FAIL [$mode]: bad /v1/completions: $comp"
        mode_ok=0
    fi
    idle_pass=$(awk -v p="$idle_pct" 'BEGIN { print (p < 2.0) ? 1 : 0 }')
    if [ "$idle_pass" != 1 ]; then
        echo "FAIL [$mode]: idle CPU ${idle_pct}% >= 2.0% over ${IDLE_SECS}s"
        mode_ok=0
    fi

    if [ "$mode_ok" = 1 ]; then
        echo "PASS [$mode]: health ok, /v1/completions ok, ${IDLE_SECS}s idle CPU ${idle_pct}% (< 2%)"
        echo "      health: $health"
    else
        fail=1
    fi
done
exit "$fail"
REMOTE_EOF
rc=$?

for mode in "${MODES[@]}"; do
    scp -q "${PROXMOX_HOST}:${REMOTE_LOG_DIR}/${mode}.log" "${LOG_DIR}/${SHORTHASH}-proxmox-${mode}.log" 2>/dev/null || true
done
ssh "$PROXMOX_HOST" "rm -rf '$REMOTE_LOG_DIR' '${ISO_DIR}/${ISO_NAME}' '${ISO_DIR}/${NOMODEL_ISO_NAME}'" >/dev/null 2>&1 || true

exit "$rc"
