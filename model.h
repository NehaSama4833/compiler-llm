// One step of a transformer (the stories260K model), run by the compiler.
#include "weights.h"

constexpr int HEAD = DIM / HEADS;             // 8 numbers per attention head
constexpr int KV = HEAD * KV_HEADS;           // 32 numbers kept per word, per layer

// 1. A column of 64 numbers that the compiler adds and multiplies in one go.
typedef float Col __attribute__((vector_size(64 * sizeof(float))));

// 2. A matrix stored as columns. out = column0 * x[0] + column1 * x[1] + ...
template <int ROWS, int COLS> struct Matrix {
    static constexpr int PARTS = (ROWS + 63) / 64;
    Col col[COLS][PARTS];
};

template <int ROWS, int COLS>
constexpr Matrix<ROWS, COLS> pack(const float (&m)[ROWS][COLS]) {
    Matrix<ROWS, COLS> out{};
    for (int c = 0; c < COLS; ++c)
        for (int p = 0; p < out.PARTS; ++p) {
            float t[64] = {};                 // gcc cannot set one lane, so fill an array first
            for (int i = 0; i < 64 && p * 64 + i < ROWS; ++i) t[i] = m[p * 64 + i][c];
            out.col[c][p] = __builtin_bit_cast(Col, t);
        }
    return out;
}

template <int ROWS, int COLS>
constexpr void times(const Matrix<ROWS, COLS>& m, const float* x, float* out) {
    Col sum[Matrix<ROWS, COLS>::PARTS] = {};
    for (int c = 0; c < COLS; ++c)
        for (int p = 0; p < m.PARTS; ++p) sum[p] += m.col[c][p] * x[c];
    for (int i = 0; i < ROWS; ++i) out[i] = sum[i / 64][i % 64];
}

struct Layer {
    Matrix<DIM, DIM> q, o;
    Matrix<KV, DIM> k, v;
    Matrix<HIDDEN, DIM> in, gate;
    Matrix<DIM, HIDDEN> out;
};

constexpr Layer make_layer(int l) {
    return {pack(wq[l]), pack(wo[l]), pack(wk[l]), pack(wv[l]), pack(w1[l]), pack(w3[l]), pack(w2[l])};
}
constexpr Layer layer[LAYERS] = {make_layer(0), make_layer(1), make_layer(2), make_layer(3), make_layer(4)};
constexpr auto to_words = pack(embedding);

// 3. Small maths
constexpr float exp_(float x) { return x < -80.0f ? 0.0f : __builtin_expf(x); }

constexpr void normalise(const float* x, const float* weight, float* out) {
    float s = 0;
    for (int i = 0; i < DIM; ++i) s += x[i] * x[i];
    float scale = 1.0f / __builtin_sqrtf(s / DIM + 1e-5f);
    for (int i = 0; i < DIM; ++i) out[i] = x[i] * scale * weight[i];
}

// 4. Turn pairs of numbers by an angle, so the model knows where each word is
constexpr void rotate(float* v, int n, int pos) {
    for (int i = 0; i < n; i += 2) {
        int j = i % HEAD;
        float angle = pos / __builtin_powf(10000.0f, float(j) / HEAD);
        float c = __builtin_cosf(angle), s = __builtin_sinf(angle);
        float a = v[i], b = v[i + 1];
        v[i] = a * c - b * s;
        v[i + 1] = a * s + b * c;
    }
}

// 5. What one step leaves behind for the next one
struct State {
    int token;                    // the word this step predicted
    int pos;
    float key[LAYERS][KV];
    float value[LAYERS][KV];
    const State* before;          // the previous step, to look back at older words
};

// 6. The model: read one word, predict the next
constexpr State step(int token, const State* before) {
    State now{};
    now.pos = before ? before->pos + 1 : 0;
    now.before = before;

    float x[DIM] = {};
    for (int i = 0; i < DIM; ++i) x[i] = embedding[token][i];

    for (int l = 0; l < LAYERS; ++l) {
        float n[DIM] = {}, q[DIM] = {}, mixed[DIM] = {}, add[DIM] = {};
        normalise(x, norm_att[l], n);
        times(layer[l].q, n, q);
        times(layer[l].k, n, now.key[l]);
        times(layer[l].v, n, now.value[l]);
        rotate(q, DIM, now.pos);
        rotate(now.key[l], KV, now.pos);

        // attention: how much should this word look at each earlier word?
        for (int h = 0; h < HEADS; ++h) {
            int at = h / (HEADS / KV_HEADS) * HEAD;
            float score[256] = {}, best = -1e30f, total = 0;
            for (const State* s = &now; s; s = s->before) {
                float d = 0;
                for (int i = 0; i < HEAD; ++i) d += q[h * HEAD + i] * s->key[l][at + i];
                score[s->pos] = d / __builtin_sqrtf(float(HEAD));
                if (score[s->pos] > best) best = score[s->pos];
            }
            for (int p = 0; p <= now.pos; ++p) total += score[p] = exp_(score[p] - best);
            for (const State* s = &now; s; s = s->before)
                for (int i = 0; i < HEAD; ++i) mixed[h * HEAD + i] += score[s->pos] / total * s->value[l][at + i];
        }
        times(layer[l].o, mixed, add);
        for (int i = 0; i < DIM; ++i) x[i] += add[i];

        // feed forward: think about it
        float a[HIDDEN] = {}, b[HIDDEN] = {};
        normalise(x, norm_ffn[l], n);
        times(layer[l].in, n, a);
        times(layer[l].gate, n, b);
        for (int i = 0; i < HIDDEN; ++i) a[i] *= b[i] / (1.0f + exp_(-a[i]));
        times(layer[l].out, a, add);
        for (int i = 0; i < DIM; ++i) x[i] += add[i];
    }

    // 7. Score all 512 words and keep the best one
    float n[DIM] = {}, logit[VOCAB] = {};
    normalise(x, norm_final, n);
    times(to_words, n, logit);
    for (int i = 1; i < VOCAB; ++i)
        if (logit[i] > logit[now.token]) now.token = i;
    return now;
}

struct Word {
    char text[WORD_SIZE];
};

constexpr Word word_number(int n) {
    Word w{};
    for (int i = 0; i < WORD_SIZE; ++i) w.text[i] = vocab_words[n][i];
    return w;
}
