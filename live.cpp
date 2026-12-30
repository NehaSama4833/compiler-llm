// Same story, but the compiler blurts out each word as soon as it has it
#include "model.h"

// Ignoring a [[nodiscard]] result makes g++ warn, and the warning names the word
[[nodiscard]] constexpr int listen() { return 0; }
template <int N, Word WORD> constexpr int say() {
    listen();
    return 0;
}

template <int N> struct Story {
    static constexpr State state = step(Story<N - 1>::state.token, &Story<N - 1>::state);
    static_assert(say<N, word_number(state.token)>() == 0);
};
template <> struct Story<0> {
    static constexpr State state = step(1, nullptr);
    static constexpr int said = say<0, word_number(state.token)>();
};

int last = Story<99>::state.token;
