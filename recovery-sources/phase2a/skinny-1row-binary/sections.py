#!/usr/bin/env python3
"""Print each Mach-O section of a GPU slice as name, size, sha256 (64-bit Mach-O, LC_SEGMENT_64 only)."""
import hashlib, struct, sys
data = open(sys.argv[1], 'rb').read()
magic, cpu, sub, ftype, ncmds, sizecmds, flags, _ = struct.unpack_from('<IiiIIIII', data, 0)
off = 32
for _ in range(ncmds):
    cmd, size = struct.unpack_from('<II', data, off)
    if cmd == 0x19:  # LC_SEGMENT_64
        segname = data[off+8:off+24].rstrip(b'\0').decode()
        nsects = struct.unpack_from('<I', data, off+64)[0]
        s = off + 72
        for i in range(nsects):
            sect = data[s:s+16].rstrip(b'\0').decode(); seg = data[s+16:s+32].rstrip(b'\0').decode()
            addr, sz, fo = struct.unpack_from('<QQI', data, s+32)
            body = data[fo:fo+sz] if fo else b''
            print(f"{seg},{sect} size={sz} sha256={hashlib.sha256(body).hexdigest()}")
            if len(sys.argv) > 2 and sect == sys.argv[2]: open(sys.argv[3], 'wb').write(body)
            s += 80
    off += size
