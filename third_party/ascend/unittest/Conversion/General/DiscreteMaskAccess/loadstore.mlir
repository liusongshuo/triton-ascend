// RUN: triton-opt --discrete-mask-access-conversion --split-input-file %s | FileCheck %s

// CHECK-LABEL: tt.func @discrete_load
// CHECK-NOT: arith.select
// CHECK: %[[MASK_TENSOR:.*]] = arith.extui {{.*}} : tensor<1024xi1> to tensor<1024xi8>
// CHECK: scf.for
// CHECK: %[[MASK_LANE:.*]] = tensor.extract %[[MASK_TENSOR]]{{.*}} : tensor<1024xi8>
// CHECK: %[[MASK:.*]] = arith.cmpi ne, %[[MASK_LANE]], {{.*}} : i8
// CHECK: %[[PTR:.*]] = tt.addptr %arg0, {{.*}} : !tt.ptr<i32>, i64
// CHECK: %[[VALUE:.*]] = scf.if %[[MASK]] -> (i32) {
// CHECK: tt.load %[[PTR]] : !tt.ptr<i32>
// CHECK: } else {
// CHECK: scf.yield %{{.*}} : i32
// CHECK: }
// CHECK: tensor.insert %[[VALUE]]
// CHECK: tt.store %{{.*}}, %{{.*}} : tensor<1024x!tt.ptr<i32>>
tt.func @discrete_load(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>) {
  %cst = arith.constant dense<0> : tensor<1024xi32>
  %cst_0 = arith.constant dense<200> : tensor<1024xi32>
  %cst_1 = arith.constant dense<400> : tensor<1024xi32>
  %0 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
  %1 = arith.cmpi slt, %0, %cst_0 : tensor<1024xi32>
  %2 = arith.cmpi sgt, %0, %cst_1 : tensor<1024xi32>
  %3 = arith.ori %1, %2 : tensor<1024xi1>
  %4 = tt.splat %arg0 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
  %5 = tt.addptr %4, %0 : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
  %6 = tt.splat %arg1 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
  %7 = tt.addptr %6, %0 : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
  %8 = tt.load %5, %3, %cst : tensor<1024x!tt.ptr<i32>>
  tt.store %7, %8 : tensor<1024x!tt.ptr<i32>>
  tt.return
}

// CHECK-LABEL: tt.func @discrete_load_without_other
// CHECK-NOT: arith.select
// CHECK: %[[MASK_TENSOR:.*]] = arith.extui {{.*}} : tensor<1024xi1> to tensor<1024xi8>
// CHECK: scf.for
// CHECK: %[[MASK_LANE:.*]] = tensor.extract %[[MASK_TENSOR]]{{.*}} : tensor<1024xi8>
// CHECK: %[[MASK:.*]] = arith.cmpi ne, %[[MASK_LANE]], {{.*}} : i8
// CHECK: %[[PTR:.*]] = tt.addptr %arg0, {{.*}} : !tt.ptr<i32>, i64
// CHECK: %[[VALUE:.*]] = scf.if %[[MASK]] -> (i32) {
// CHECK: tt.load %[[PTR]] : !tt.ptr<i32>
// CHECK: } else {
// CHECK: scf.yield %{{.*}} : i32
// CHECK: }
// CHECK: tensor.insert %[[VALUE]]
// CHECK: tt.store %{{.*}}, %{{.*}} : tensor<1024x!tt.ptr<i32>>
tt.func @discrete_load_without_other(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>) {
  %cst = arith.constant dense<0> : tensor<1024xi32>
  %cst_0 = arith.constant dense<200> : tensor<1024xi32>
  %cst_1 = arith.constant dense<400> : tensor<1024xi32>
  %0 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
  %1 = arith.cmpi slt, %0, %cst_0 : tensor<1024xi32>
  %2 = arith.cmpi sgt, %0, %cst_1 : tensor<1024xi32>
  %3 = arith.ori %1, %2 : tensor<1024xi1>
  %4 = tt.splat %arg0 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
  %5 = tt.addptr %4, %0 : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
  %6 = tt.splat %arg1 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
  %7 = tt.addptr %6, %0 : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
  %8 = tt.load %5, %3 : tensor<1024x!tt.ptr<i32>>
  tt.store %7, %8 : tensor<1024x!tt.ptr<i32>>
  tt.return
}

// CHECK-LABEL: tt.func @discrete_store
// CHECK-NOT: arith.select
// CHECK: %[[VALUE:.*]] = tt.load {{.*}} : tensor<1024x!tt.ptr<i32>>
// CHECK: %[[MASK_TENSOR:.*]] = arith.extui {{.*}} : tensor<1024xi1> to tensor<1024xi8>
// CHECK: scf.for
// CHECK: %[[MASK_LANE:.*]] = tensor.extract %[[MASK_TENSOR]]{{.*}} : tensor<1024xi8>
// CHECK: %[[MASK:.*]] = arith.cmpi ne, %[[MASK_LANE]], {{.*}} : i8
// CHECK: %[[PTR:.*]] = tt.addptr %arg1, {{.*}} : !tt.ptr<i32>, i64
// CHECK: %[[LANE:.*]] = tensor.extract %[[VALUE]]
// CHECK: scf.if %[[MASK]] {
// CHECK: tt.store %[[PTR]], %[[LANE]] : !tt.ptr<i32>
// CHECK: }
// CHECK-NOT: sync_block_lock
// CHECK-NOT: tt.load %arg1
// CHECK: tt.return
tt.func @discrete_store(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>) {
  %cst = arith.constant dense<0> : tensor<1024xi32>
  %cst_0 = arith.constant dense<200> : tensor<1024xi32>
  %cst_1 = arith.constant dense<400> : tensor<1024xi32>
  %0 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
  %1 = arith.cmpi slt, %0, %cst_0 : tensor<1024xi32>
  %2 = arith.cmpi sgt, %0, %cst_1 : tensor<1024xi32>
  %3 = arith.ori %1, %2 : tensor<1024xi1>
  %4 = tt.splat %arg0 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
  %5 = tt.addptr %4, %0 : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
  %6 = tt.splat %arg1 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
  %7 = tt.addptr %6, %0 : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
  %8 = tt.load %5 : tensor<1024x!tt.ptr<i32>>
  tt.store %7, %8, %3 : tensor<1024x!tt.ptr<i32>>
  tt.return
}
