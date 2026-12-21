// RUN: triton-opt --triton-to-linalg %s | FileCheck %s

// Multi-result reductions that are not argmin/argmax cannot use linalg.reduce
// (BiShengIR's VReduce only supports a single input or a value/index pair), so
// they are lowered to explicit scalar loops.

// CHECK-LABEL: func.func @two_input_reduce
// CHECK-NOT: linalg.reduce
// CHECK-NOT: "tt.reduce"
// CHECK: scf.for
// CHECK: scf.yield
// CHECK-NOT: linalg.reduce
// CHECK-NOT: "tt.reduce"
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @two_input_reduce(%x_ptr: !tt.ptr<f32>, %out0: !tt.ptr<f32>, %out1: !tt.ptr<f32>) attributes {noinline = false} {
    %offsets = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %ptrs = tt.splat %x_ptr : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %addrs = tt.addptr %ptrs, %offsets : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
    %x = tt.load %addrs : tensor<64x!tt.ptr<f32>>
    %x2 = arith.mulf %x, %x : tensor<64xf32>
    %0:2 = "tt.reduce"(%x, %x2) <{axis = 0 : i32}> ({
    ^bb0(%a0: f32, %a1: f32, %b0: f32, %b1: f32):
      %s0 = arith.addf %a0, %b0 : f32
      %s1 = arith.addf %a1, %b1 : f32
      tt.reduce.return %s0, %s1 : f32, f32
    }) : (tensor<64xf32>, tensor<64xf32>) -> (f32, f32)
    tt.store %out0, %0#0 : !tt.ptr<f32>
    tt.store %out1, %0#1 : !tt.ptr<f32>
    tt.return
  }
}

// A pass-through result can leave only one live combiner op; it must still use
// the extended multi-result path rather than the single-input converter.
// CHECK-LABEL: func.func @two_input_pass_through
// CHECK-NOT: linalg.reduce
// CHECK-NOT: "tt.reduce"
// CHECK: scf.for
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @two_input_pass_through(%x_ptr: !tt.ptr<f32>, %out0: !tt.ptr<f32>, %out1: !tt.ptr<f32>) attributes {noinline = false} {
    %offsets = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %ptrs = tt.splat %x_ptr : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %addrs = tt.addptr %ptrs, %offsets : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
    %x = tt.load %addrs : tensor<64x!tt.ptr<f32>>
    %0:2 = "tt.reduce"(%x, %x) <{axis = 0 : i32}> ({
    ^bb0(%a0: f32, %a1: f32, %b0: f32, %b1: f32):
      %s = arith.addf %a0, %b0 : f32
      tt.reduce.return %s, %a1 : f32, f32
    }) : (tensor<64xf32>, tensor<64xf32>) -> (f32, f32)
    tt.store %out0, %0#0 : !tt.ptr<f32>
    tt.store %out1, %0#1 : !tt.ptr<f32>
    tt.return
  }
}

// CHECK-LABEL: func.func @two_input_reduce_2d_axis1
// CHECK-NOT: linalg.reduce
// CHECK-NOT: "tt.reduce"
// CHECK: scf.for
// CHECK: scf.for
// CHECK: tensor.insert
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @two_input_reduce_2d_axis1(%x_ptr: !tt.ptr<f32>, %out0: !tt.ptr<f32>, %out1: !tt.ptr<f32>) attributes {noinline = false} {
    %r = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %c = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %r2 = tt.expand_dims %r {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
    %c2 = tt.expand_dims %c {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %offs = tt.broadcast %r2 : tensor<16x1xi32> -> tensor<16x16xi32>
    %c2b = tt.broadcast %c2 : tensor<1x16xi32> -> tensor<16x16xi32>
    %offs2 = arith.addi %offs, %c2b : tensor<16x16xi32>
    %ptrs = tt.splat %x_ptr : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
    %addr = tt.addptr %ptrs, %offs2 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi32>
    %x = tt.load %addr : tensor<16x16x!tt.ptr<f32>>
    %x2 = arith.mulf %x, %x : tensor<16x16xf32>
    %0:2 = "tt.reduce"(%x, %x2) <{axis = 1 : i32}> ({
    ^bb0(%a0: f32, %a1: f32, %b0: f32, %b1: f32):
      %s0 = arith.addf %a0, %b0 : f32
      %s1 = arith.addf %a1, %b1 : f32
      tt.reduce.return %s0, %s1 : f32, f32
    }) : (tensor<16x16xf32>, tensor<16x16xf32>) -> (tensor<16xf32>, tensor<16xf32>)
    %o0 = tt.splat %out0 : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %o1 = tt.splat %out1 : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %p0 = tt.addptr %o0, %r : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %p1 = tt.addptr %o1, %r : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    tt.store %p0, %0#0 : tensor<16x!tt.ptr<f32>>
    tt.store %p1, %0#1 : tensor<16x!tt.ptr<f32>>
    tt.return
  }
}
