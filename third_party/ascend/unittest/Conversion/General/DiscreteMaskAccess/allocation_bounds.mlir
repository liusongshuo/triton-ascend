// RUN: triton-opt --discrete-mask-allocation-bounds --split-input-file %s | FileCheck %s

// CHECK: module attributes {hacc.discrete_mask_allocation_bounds =
// CHECK-SAME: pointer_arg_count
// CHECK-SAME: hidden_argument_types
// CHECK-LABEL: tt.func @masked
// CHECK-SAME: %__discrete_mask_allocation_lower_0: i64
// CHECK-SAME: %__discrete_mask_allocation_upper_0: i64
// CHECK-SAME: %__discrete_mask_allocation_lower_1: i64
// CHECK-SAME: %__discrete_mask_allocation_upper_1: i64
tt.func @masked(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>, %n: i32) {
  %cst = arith.constant dense<0> : tensor<1024xi32>
  %lane = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
  %mask = arith.cmpi slt, %lane, %cst : tensor<1024xi32>
  %src = tt.splat %arg0 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
  %src_ptrs = tt.addptr %src, %lane : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
  %dst = tt.splat %arg1 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
  %value = tt.load %src_ptrs, %mask, %cst : tensor<1024x!tt.ptr<i32>>
  tt.store %dst, %value : tensor<1024x!tt.ptr<i32>>
  tt.return
}

// -----

// Bounds go before the originalGridX/Y arguments appended by graph optimize.
// CHECK: module attributes {hacc.discrete_mask_allocation_bounds =
// CHECK-LABEL: tt.func @with_grid
// CHECK-SAME: %__discrete_mask_allocation_lower_0: i64
// CHECK-SAME: %__discrete_mask_allocation_upper_0: i64
// CHECK-SAME: loc("__hacc_original_grid_x")
// CHECK-SAME: loc("__hacc_original_grid_y")
tt.func @with_grid(%arg0: !tt.ptr<i32>, %x: i32 loc("__hacc_original_grid_x"), %y: i32 loc("__hacc_original_grid_y")) {
  %cst = arith.constant dense<0> : tensor<1024xi32>
  %lane = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
  %mask = arith.cmpi slt, %lane, %cst : tensor<1024xi32>
  %src = tt.splat %arg0 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
  %src_ptrs = tt.addptr %src, %lane : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
  %value = tt.load %src_ptrs, %mask, %cst : tensor<1024x!tt.ptr<i32>>
  tt.return
}

// -----

// A kernel without a masked load does not need the hidden bounds contract.
// CHECK-NOT: hacc.discrete_mask_allocation_bounds
// CHECK-NOT: __discrete_mask_allocation_lower_
// CHECK-LABEL: tt.func @no_mask
tt.func @no_mask(%dst: !tt.ptr<i32>, %value: i32) {
  tt.store %dst, %value : !tt.ptr<i32>
  tt.return
}
