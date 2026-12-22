"""Verify C++ datagrams against UCI HAR and replay them in a chosen order."""
import argparse
from pathlib import Path
import socket
import struct
import subprocess

from tools.uci_har import load_split, open_dataset

HOST = "127.0.0.1"
HEADER = struct.Struct("!2sBBI")


def replay(demo: Path, window_id: int, packets: dict[int, bytes], order: list[int]) -> None:
    print("Replay order", order)
    with subprocess.Popen(
        [demo, "assemble", str(window_id)], stdout=subprocess.PIPE, text=True
    ) as receiver:
        ready = receiver.stdout.readline().strip()
        if not ready.startswith(f"Listening on {HOST}:"):
            raise RuntimeError("Receiver failed to start on loopback")
        port = int(ready.rsplit(":", 1)[1])
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            sender.bind((HOST, 0))
            for index in order:
                sender.sendto(packets[index], (HOST, port))
        summary, _ = receiver.communicate(timeout=5)
        print(summary.strip())
        # A deliberate omission should expire. Treat an unexpected outcome as a failed check.
        complete = set(order) == packets.keys()
        expected = (0, " | complete |") if complete else (2, " | expired |")
        if receiver.returncode != expected[0] or expected[1] not in summary:
            raise RuntimeError("Unexpected reassembly outcome")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", type=Path, help="Path to the CMake udp_demo executable")
    parser.add_argument("--window", type=int, default=0, help="Zero-based training window ID")
    parser.add_argument("--order", type=int, nargs="*", choices=range(4), default=[0, 1, 2, 3],
                        help="Packet indices to replay. An empty list drops all four.")
    args = parser.parse_args()
    demo = args.demo.resolve(strict=True)
    with open_dataset() as archive:
        windows, _, _ = load_split(archive, "train")
    if not 0 <= args.window < len(windows):
        parser.error(f"Expected a window ID in 0..{len(windows) - 1}")
    window = windows[args.window]
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
        receiver.bind((HOST, 0))
        receiver.settimeout(3)
        port = receiver.getsockname()[1]
        subprocess.run(
            [demo, "send-window", str(port), str(args.window)],
            input=window.tobytes(), check=True, timeout=5, stdout=subprocess.DEVNULL,
        )
        packets = {}
        for _ in range(4):
            data, peer = receiver.recvfrom(777)
            if peer[0] != HOST or len(data) != 776:
                raise ValueError("Unexpected sender or datagram length")
            magic, version, index, window_id = HEADER.unpack_from(data)
            if (magic, version, window_id) != (b"ST", 1, args.window):
                raise ValueError("Unexpected packet header")
            if index >= 4 or index in packets:
                raise ValueError("Invalid or duplicate packet index")
            packets[index] = data
            start = index * 32
            expected = window[start:start + 32].astype(">f4").tobytes()
            if data[HEADER.size:] != expected:
                raise ValueError(f"Packet {index} differs from the original sensor readings")
            print(f"Window {window_id} | packet {index} | rows {start:3d}–{start + 31:3d} "
                  f"| {len(data)} bytes")
    print(f"Verified {window.size} float32 readings byte for byte")
    replay(demo, args.window, packets, args.order)


if __name__ == "__main__":
    main()
