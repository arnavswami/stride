"""Exercise udp_demo with real IPv4 loopback datagrams and no fixed ports."""
import socket
import struct
import subprocess
import sys
import unittest

HOST = "127.0.0.1"
PAYLOAD = bytes(i % 251 for i in range(768))
WINDOW = struct.pack("=768f", *range(768))


def packet(index: int, window: int = 42) -> bytes:
    return struct.pack("!2sBBI192f", b"ST", 1, index, window, *range(192*index, 192*(index+1)))


class LoopbackTests(unittest.TestCase):
    def exchange(self, *datagrams: bytes, inspect: bool = False) -> tuple[int, str, str]:
        command = "inspect" if inspect else "receive"
        with subprocess.Popen(
            [DEMO, command, "3000"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        ) as receiver:
            # Waiting for the bound port avoids a race between the two processes.
            ready = receiver.stdout.readline().strip()
            self.assertTrue(ready.startswith(f"Listening on {HOST}:"), ready)
            port = int(ready.rsplit(":", 1)[1])
            if datagrams:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
                    for data in datagrams:
                        sender.sendto(data, (HOST, port))
            elif inspect:
                subprocess.run([DEMO, "send-window", str(port), "42"], input=WINDOW,
                               check=True, timeout=5)
            else:
                subprocess.run([DEMO, "send", str(port)], check=True, timeout=5)
            out, err = receiver.communicate(timeout=5)
            return receiver.returncode, out, err

    def assemble(self, *events: tuple[int, bytes]) -> tuple[int, str]:
        with subprocess.Popen(
            [DEMO, "assemble", "42"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        ) as receiver:
            ready = receiver.stdout.readline().strip()
            self.assertTrue(ready.startswith(f"Listening on {HOST}:"), ready)
            port = int(ready.rsplit(":", 1)[1])
            with (socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as a,
                  socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as b):
                a.bind((HOST, 0))
                b.bind((HOST, 0))
                for source, data in events:
                    (a, b)[source].sendto(data, (HOST, port))
            out, err = receiver.communicate(timeout=5)
            self.assertFalse(err, err)
            return receiver.returncode, out.strip()

    def test_reassembles_unique_packets(self):
        code, out = self.assemble(*[(0, packet(i)) for i in (2, 0, 2, 3, 1)])
        self.assertEqual(code, 0)
        self.assertEqual(out, "Window 42 | duplicates 1 | complete | 128 samples")

    def test_incomplete_request(self):
        code, out = self.assemble((0, packet(2)), (0, packet(0)), (0, packet(2)), (0, packet(3)))
        self.assertEqual(code, 2)
        self.assertEqual(out, "Window 42 | duplicates 1 | expired | missing 1 | discarded")
        code, out = self.assemble()
        self.assertEqual(code, 2)
        self.assertIn("expired | missing 0 1 2 3", out)

    def test_rejects_conflicting_duplicate(self):
        changed = packet(1)[:-4] + struct.pack("!f", -1.0)
        code, out = self.assemble((0, packet(1)), (0, changed))
        self.assertEqual(code, 2)
        self.assertIn("conflicting duplicate | discarded", out)

    def test_isolates_sender_and_window(self):
        events = (
            (1, packet(0) + b"extra"), (1, packet(0, 99)),  # Neither can claim the request.
            (0, packet(0)), (0, packet(1)), (0, packet(3)), (0, packet(2, 99)), (1, packet(2)),
        )
        code, out = self.assemble(*events)
        self.assertEqual(code, 2)
        self.assertIn("expired | missing 2 |", out)
        code, out = self.assemble(*events, (0, packet(2)))
        self.assertEqual(code, 0)
        self.assertIn("duplicates 0 | complete |", out)

    def test_two_cpp_processes(self):
        code, out, err = self.exchange()
        self.assertEqual(code, 0, err)
        self.assertIn("Verified 768 bytes", out)

    def test_sender_bytes_and_address(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
            receiver.bind((HOST, 0))
            receiver.settimeout(3)
            port = receiver.getsockname()[1]
            subprocess.run([DEMO, "send", str(port)], check=True, timeout=5)
            data, peer = receiver.recvfrom(769)
            self.assertEqual(peer[0], HOST)
            self.assertEqual(data, PAYLOAD)

    def test_rejects_bad_datagrams(self):
        for data in (b"", PAYLOAD[:-1], PAYLOAD + b"extra", bytes(768)):
            with self.subTest(size=len(data)):
                code, _, err = self.exchange(data)
                self.assertNotEqual(code, 0)
                self.assertIn("payload bytes" if len(data) == 768 else "datagram length", err)

    def test_inspect_sensor_window(self):
        code, out, err = self.exchange(inspect=True)
        self.assertEqual(code, 0, err)
        self.assertCountEqual(out.splitlines(), [
            f"Window 42 packet {i} samples {32*i}-{32*i+31}" for i in range(4)
        ])

    def test_reverse_packet_order(self):
        packets = [struct.pack("!2sBBI", b"ST", 1, i, 0xffffffff) + bytes(768)
                   for i in reversed(range(4))]
        code, out, err = self.exchange(*packets, inspect=True)
        self.assertEqual(code, 0, err)
        self.assertCountEqual(out.splitlines(), [
            f"Window 4294967295 packet {i} samples {32*i}-{32*i+31}" for i in range(4)
        ])

    def test_rejects_invalid_sensor_packets(self):
        packet = struct.pack("!2sBBI", b"ST", 1, 0, 1) + bytes(768)
        invalid = [packet[:-1], packet + b"extra", b"ST\x02" + packet[3:]]
        for value in (float("nan"), float("inf"), float("-inf")):
            invalid.append(packet[:-4] + struct.pack("!f", value))
        for i, data in enumerate(invalid):
            with self.subTest(case=i):
                code, _, err = self.exchange(data, inspect=True)
                self.assertNotEqual(code, 0)
                self.assertIn("Invalid sensor packet", err)

    def test_bad_window_sends_nothing(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
            receiver.bind((HOST, 0))
            receiver.setblocking(False)
            port = receiver.getsockname()[1]
            for data in (WINDOW[:-1], WINDOW + b"x", WINDOW[:-4] + struct.pack("=f", float("nan"))):
                with self.subTest(size=len(data)):
                    result = subprocess.run([DEMO, "send-window", str(port), "0"],
                                            input=data, capture_output=True, timeout=5)
                    self.assertEqual(result.returncode, 1)
                    with self.assertRaises(BlockingIOError):
                        receiver.recvfrom(777)

    def test_no_sender(self):
        result = subprocess.run([DEMO, "receive", "100"], capture_output=True, timeout=5)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"Receive timed out", result.stderr)

    def test_invalid_arguments(self):
        for args in (["send"], ["send", "0"], ["send", "65536"], ["send", "12abc"],
                     ["receive", "0"], ["receive", "-1"], ["receive", "100", "extra"],
                     ["send-window", "100", "4294967296"], ["send-window", "100", "-1"],
                     ["send-window", "100"], ["inspect", "0"], ["assemble"],
                     ["assemble", "42", "0"], ["assemble", "42", "65536"],
                     ["assemble", "4294967296"]):
            with self.subTest(args=args):
                result = subprocess.run([DEMO, *args], capture_output=True, timeout=5)
                self.assertEqual(result.returncode, 1)
                self.assertFalse(result.stdout)


if __name__ == "__main__":
    DEMO = sys.argv.pop(1)
    unittest.main()
