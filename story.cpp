#include "model.h"
#include <utility>

constexpr int LENGTH = 100;

// Each word is its own small compile-time sum, built on the one before
template <int N> struct Story {
    static constexpr State state = step(Story<N - 1>::state.token, &Story<N - 1>::state);
};
template <> struct Story<0> {
    static constexpr State state = step(1, nullptr);
};

struct Text {
    char data[LENGTH * WORD_SIZE];
    int length;
    constexpr int size() const { return length; }
    constexpr const char* c_str() const { return data; }
};

template <int... N> constexpr Text join(std::integer_sequence<int, N...>) {
    Text t{};
    for (int token : {Story<N>::state.token...})
        for (const char* c = vocab_words[token]; *c; ++c) t.data[t.length++] = *c;
    return t;
}

template <Text T> struct story_is;

story_is<join(std::make_integer_sequence<int, LENGTH>{})> tell_me;
