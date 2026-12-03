"""Write the Fibonacci guest's expected public output to stdout."""

import argparse
import struct
import sys


MODULUS = 7919


def fibonacci_pair(n):
    """Return F(n) and F(n + 1) modulo MODULUS by fast doubling."""
    if n == 0:
        return 0, 1
    a, b = fibonacci_pair(n // 2)
    even = a * (2 * b - a) % MODULUS
    odd = (a * a + b * b) % MODULUS
    if n % 2 == 0:
        return even, odd
    return odd, (even + odd) % MODULUS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, help="unsigned 32-bit guest input")
    args = parser.parse_args()
    if not 0 <= args.n <= 0xFFFFFFFF:
        parser.error("n must fit in an unsigned 32-bit integer")
    sys.stdout.buffer.write(struct.pack("<III", args.n, *fibonacci_pair(args.n)))


if __name__ == "__main__":
    main()
