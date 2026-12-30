# a story inside a compiler error

i made g++ run a tiny language model while it compiles. there is no program to run. you compile, it "fails", and the error message is a story.

```
Once upon a time, there was a little girl named Lily. She loved to play outside in the park.
```

## try it

```
g++ -std=c++20 -c story.cpp
```

give it a minute or so. it looks stuck but it is thinking.

i ran it with g++ 16.2 on windows.

## word by word

`live.cpp` tells the same story, one word at a time. g++ raises a warning for every word and this PowerShell line keeps only the word:

```powershell
g++ -std=c++20 -c live.cpp 2>&1 | ForEach-Object { if ("$_" -match 'In instantiation of.*WORD = Word\{"(.*?)(\\000)*"\}') { Write-Host -NoNewline (($matches[1] -replace '<0x0A>', "`n") -replace '\\([''"])', '$1') } }
```

## what is going on

- `constexpr` lets the compiler do maths while compiling
- the model is just a lot of that maths (mostly matrix times vector)
- every word piece is one compile time step, built on the one before
- the final text is put inside a type that was never defined, so g++ has to print it while complaining

## files

- `story.cpp` asks for the story
- `live.cpp` is the word by word version
- `model.h` is one step of the transformer
- `weights.h` is the model's numbers and its 512 word pieces
- `weights.py` made `weights.h`

## credit

the model is stories260K by Andrej Karpathy, from [llama2.c](https://github.com/karpathy/llama2.c). i did not train it. to rebuild `weights.h`, download `stories260K.bin` and `tok512.bin` from [here](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K) and run `python weights.py`.
