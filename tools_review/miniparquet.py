"""Bộ đọc parquet tối thiểu (chỉ để đọc per_user/gates.parquet do pyarrow ghi, khi không có pyarrow).
Hỗ trợ: codec UNCOMPRESSED/SNAPPY/GZIP; encoding PLAIN, RLE_DICTIONARY/PLAIN_DICTIONARY, RLE (def level);
kiểu INT32/INT64/FLOAT/DOUBLE/BYTE_ARRAY; cột phẳng."""
import struct, zlib
import numpy as np


class T:  # thrift compact reader
    def __init__(self, b, pos=0):
        self.b, self.p = b, pos

    def byte(self):
        v = self.b[self.p]; self.p += 1; return v

    def varint(self):
        r = s = 0
        while True:
            c = self.byte(); r |= (c & 0x7F) << s
            if not c & 0x80: return r
            s += 7

    def zz(self):
        v = self.varint(); return (v >> 1) ^ -(v & 1)

    def binary(self):
        n = self.varint(); v = self.b[self.p:self.p + n]; self.p += n; return bytes(v)

    def value(self, t):
        if t in (1, 2): return t == 1
        if t == 3: return self.byte()
        if t in (4, 5, 6): return self.zz()
        if t == 7: v = struct.unpack('<d', self.b[self.p:self.p + 8])[0]; self.p += 8; return v
        if t == 8: return self.binary()
        if t in (9, 10):
            h = self.byte(); n = h >> 4; et = h & 0xF
            if n == 15: n = self.varint()
            return [self.value(et) if et not in (1, 2) else (self.byte() == 1) for _ in range(n)]
        if t == 12: return self.struct()
        raise ValueError(t)

    def struct(self):
        out, last = {}, 0
        while True:
            h = self.byte()
            if h == 0: return out
            d, t = h >> 4, h & 0xF
            fid = last + d if d else self.zz()
            last = fid
            out[fid] = self.value(t)


def snappy_decompress(b):
    t = T(b); n = t.varint(); pos = t.p; out = bytearray()
    while pos < len(b):
        tag = b[pos]; pos += 1; k = tag & 3
        if k == 0:
            ln = tag >> 2
            if ln >= 60:
                nb = ln - 59; ln = int.from_bytes(b[pos:pos + nb], 'little'); pos += nb
            ln += 1; out += b[pos:pos + ln]; pos += ln
        else:
            if k == 1: ln = ((tag >> 2) & 7) + 4; off = ((tag >> 5) << 8) | b[pos]; pos += 1
            elif k == 2: ln = (tag >> 2) + 1; off = int.from_bytes(b[pos:pos + 2], 'little'); pos += 2
            else: ln = (tag >> 2) + 1; off = int.from_bytes(b[pos:pos + 4], 'little'); pos += 4
            s = len(out) - off
            for i in range(ln): out.append(out[s + i])
    assert len(out) == n
    return bytes(out)


def rle_hybrid(b, pos, bw, count):
    out = []
    while len(out) < count:
        h = 0; s = 0
        while True:
            c = b[pos]; pos += 1; h |= (c & 0x7F) << s
            if not c & 0x80: break
            s += 7
        if h & 1:
            ng = h >> 1; nbytes = ng * bw
            bits = int.from_bytes(b[pos:pos + nbytes], 'little'); pos += nbytes
            mask = (1 << bw) - 1
            for i in range(ng * 8): out.append((bits >> (i * bw)) & mask)
        else:
            run = h >> 1; w = (bw + 7) // 8
            v = int.from_bytes(b[pos:pos + w], 'little'); pos += w
            out.extend([v] * run)
    return out[:count], pos


DT = {1: '<i4', 2: '<i8', 4: '<f4', 5: '<f8'}


def plain_values(data, p, typ, n):
    if typ in DT:
        return np.frombuffer(data, DT[typ], n, p)
    if typ == 6:
        out = []
        for _ in range(n):
            ln = struct.unpack_from('<I', data, p)[0]; p += 4
            out.append(bytes(data[p:p + ln]).decode()); p += ln
        return np.array(out, dtype=object)
    raise NotImplementedError(typ)


def read(path):
    raw = open(path, 'rb').read()
    flen = struct.unpack('<I', raw[-8:-4])[0]
    meta = T(raw, len(raw) - 8 - flen).struct()
    schema = meta[2][1:]
    cols = {}
    for rg in meta[4]:
        for cc in rg[1]:
            md = cc[3]; name = b'.'.join(md[3]).decode(); typ = md[1]; codec = md[4]; nvals = md[5]
            optional = schema[[s[4].decode() for s in schema].index(name)].get(3, 1) == 1
            pos = md.get(11, md[9]) if 11 in md else md[9]
            end = pos + md[7]; dictv = None; vals = []
            while pos < end:
                t = T(raw, pos); ph = t.struct(); pos = t.p
                comp = raw[pos:pos + ph[3]]; pos += ph[3]
                data = comp if codec == 0 else snappy_decompress(comp) if codec == 1 else zlib.decompress(comp, 31) if codec == 2 else None
                if data is None: raise NotImplementedError(f'codec {codec}')
                if ph[1] == 2:  # dictionary page
                    n = ph[7][1]
                    dictv = plain_values(data, 0, typ, n)
                    continue
                dph = ph[5]; n = dph[1]; enc = dph[2]; p = 0
                defl = None
                if optional:
                    ln = struct.unpack('<I', data[:4])[0]; defl, _ = rle_hybrid(data, 4, 1, n); p = 4 + ln
                nn = n if defl is None else sum(defl)
                if enc == 0:
                    v = plain_values(data, p, typ, nn)
                elif enc in (2, 8):
                    bw = data[p]; idx, _ = rle_hybrid(data, p + 1, bw, nn); v = dictv[np.array(idx)]
                else:
                    raise NotImplementedError(f'encoding {enc}')
                if defl is not None and nn != n:
                    full = np.full(n, np.nan); full[np.array(defl, bool)] = v; v = full
                vals.append(v)
            cols.setdefault(name, []).append(np.concatenate(vals))
    return {k: np.concatenate(v) for k, v in cols.items()}


if __name__ == '__main__':
    import sys
    d = read(sys.argv[1])
    for k, v in d.items(): print(k, v.dtype, len(v), v[:5])
