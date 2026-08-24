# Demo

`usk_physics_gauntlet.html` — interactive replay of the variable-physics runs (open in a browser).

Regenerate the trace and re-splice:

```sh
clang++ -std=c++20 -O2 -Iinclude -Itests tests/test_adaptive_physics.cpp -o build/test_adaptive_physics
./build/test_adaptive_physics demo/trace.js
```
