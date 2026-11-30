// RUN: not triton-opt --discrete-mask-access-conversion %s 2>&1 | FileCheck %s

// A pointer tensor whose base cannot be recovered as a scalar pointer (here an
// indirect tensor-of-pointers argument) cannot be lowered to a scalar access.
// The pass must fail closed instead of falling back to the unguarded full load.
// CHECK: error: cannot lower pure discrete mask safely: pure discrete load requires a static tensor shape and a pointer tensor with a recoverable scalar base
tt.func @unsupported_indirect_ptr(%ptrs: tensor<1024x!tt.ptr<i32>>, %mask: tensor<1024xi1>, %other: tensor<1024xi32>, %out: !tt.ptr<i32>) {
  %0 = tt.load %ptrs, %mask, %other : tensor<1024x!tt.ptr<i32>>
  %c0 = arith.constant 0 : i32
  %range = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
  %base = tt.splat %out : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
  %ptrs_out = tt.addptr %base, %range : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
  tt.store %ptrs_out, %0 : tensor<1024x!tt.ptr<i32>>
  tt.return
}
