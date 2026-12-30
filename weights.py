import struct

with open("stories260K.bin", "rb") as f:
    dim, hidden, layers, heads, kv_heads, vocab, seq = struct.unpack("7i", f.read(28))
    kv = dim // heads * kv_heads

    def read(name, *shape):
        n = 1
        for s in shape:
            n *= s
        values = struct.unpack(f"{n}f", f.read(4 * n))
        dims = "".join(f"[{s}]" for s in shape)

        def braces(v, shape):
            if len(shape) == 1:
                return "{" + ",".join(f"{x:.8e}f" for x in v) + "}"
            step = len(v) // shape[0]
            rows = (braces(v[i:i + step], shape[1:]) for i in range(0, len(v), step))
            return "{" + ",\n".join(rows) + "}"

        return f"constexpr float {name}{dims} = {braces(values, shape)};\n"

    out = [f"constexpr int DIM = {dim}, HIDDEN = {hidden}, LAYERS = {layers};\n",
           f"constexpr int HEADS = {heads}, KV_HEADS = {kv_heads}, VOCAB = {vocab};\n",
           read("embedding", vocab, dim),
           read("norm_att", layers, dim),
           read("wq", layers, dim, dim),
           read("wk", layers, kv, dim),
           read("wv", layers, kv, dim),
           read("wo", layers, dim, dim),
           read("norm_ffn", layers, dim),
           read("w1", layers, hidden, dim),
           read("w2", layers, dim, hidden),
           read("w3", layers, hidden, dim),
           read("norm_final", dim)]

with open("tok512.bin", "rb") as f:
    f.read(4)
    words = []
    for _ in range(vocab):
        _, length = struct.unpack("fi", f.read(8))
        words.append(f.read(length))

size = max(len(w) for w in words) + 1
rows = ",\n".join("{" + ",".join(str(b - 256 if b > 127 else b) for b in w + b"\0") + "}" for w in words)
out.append(f"constexpr int WORD_SIZE = {size};\n")
out.append(f"constexpr char vocab_words[{vocab}][WORD_SIZE] = {{{rows}}};\n")

with open("weights.h", "w") as f:
    f.writelines(out)
