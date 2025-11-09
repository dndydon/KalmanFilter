//
//  KalmanFilterSwiftTests.swift
//  KalmanFilterTests
//
//  Created by Don Sleeter on 10/19/25.
//  Copyright © 2025 Don Sleeter. All rights reserved.
//

import Testing
@testable import KalmanFilter


@Suite("KalmanFilter basic behavior")
struct KalmanFilterSwiftTests {

  @Test("Identity dynamics with perfect measurement collapses covariance")
  func identityPerfectMeasurement() async throws {
    let I2 = Matrix(identityOfSize: 2)
    let Z2 = Matrix(rows: 2, columns: 2)

    let x0 = Matrix(vector: [0.0, 0.0])
    let P0 = Matrix(grid: [10.0, 0.0, 0.0, 10.0], rows: 2, columns: 2)

    var kf = KalmanFilter(stateEstimatePrior: x0, errorCovariancePrior: P0)
    // Predict with identity, zero control, zero process noise
    kf = kf.predict(stateTransitionModel: I2, controlInputModel: Z2,
                    controlVector: Matrix(vector: [0.0, 0.0]), covarianceOfProcessNoise: Z2)

    print("covariance:", Z2)

    // Update with perfect measurement and zero measurement noise
    let z = Matrix(vector: [3.0, -2.0])
    let H = I2
    let R = Matrix(rows: 2, columns: 2) // zero
    kf = kf.update(measurement: z, observationModel: H, covarienceOfObservationNoise: R)

    print("kf.stateEstimatePrior:", kf.stateEstimatePrior)
    #expect(kf.stateEstimatePrior.isApproximatelyEqual(to: z))

    print("kf.errorCovariancePrior:", kf.errorCovariancePrior)
    #expect(kf.errorCovariancePrior.isApproximatelyEqual(to: Matrix(rows: 2, columns: 2)))
  }

  @Test("Control input shifts state during predict")
  func controlInputAffectsState() async throws {
    let I2 = Matrix(identityOfSize: 2)
    let Z2 = Matrix(rows: 2, columns: 2)
    let x0 = Matrix(vector: [1.0, 2.0])
    let P0 = Matrix(grid: [1.0, 0.0, 0.0, 1.0], rows: 2, columns: 2)
    let u = Matrix(vector: [0.5, -1.0])

    var kf = KalmanFilter(stateEstimatePrior: x0, errorCovariancePrior: P0)
    kf = kf.predict(stateTransitionModel: I2, controlInputModel: I2, controlVector: u, covarianceOfProcessNoise: Z2)

    #expect(kf.stateEstimatePrior.isApproximatelyEqual(to: x0 + u))
    #expect(kf.errorCovariancePrior.isApproximatelyEqual(to: P0))
  }

  @Test("Convergence under repeated noisy measurements")
  func convergenceUnderNoise() async throws {
    let I1 = Matrix(identityOfSize: 1)
    let Z1 = Matrix(rows: 1, columns: 1)
    var kf = KalmanFilter(stateEstimatePrior: Matrix(vector: [0.0]),
                          errorCovariancePrior: Matrix(grid: [10.0], rows: 1, columns: 1))

    let z = Matrix(vector: [2.0])
    let H = I1
    let R = Matrix(grid: [0.25], rows: 1, columns: 1) // sigma^2 = 0.25

    var lastError = Double.infinity
    var lastP = Double.infinity

    for _ in 0..<10 {
      kf = kf.predict(stateTransitionModel: I1, controlInputModel: Z1,
                      controlVector: Matrix(vector: [0.0]), covarianceOfProcessNoise: Z1)
      kf = kf.update(measurement: z, observationModel: H, covarienceOfObservationNoise: R)
      let err = abs(kf.stateEstimatePrior[0, 0] - z[0, 0])
      let p = kf.errorCovariancePrior[0, 0]
      #expect(err <= lastError + 1e-10)
      #expect(p <= lastP + 1e-10)
      lastError = err
      lastP = p
    }
  }

  @Test("Joseph form matches standard when R=0 and improves stability when R>0")
  func josephFormBehavior() async throws {
    let I2 = Matrix(identityOfSize: 2)
    let Z2 = Matrix(rows: 2, columns: 2)

    let x0 = Matrix(vector: [0.0, 0.0])
    let P0 = Matrix(grid: [5.0, 0.0, 0.0, 5.0], rows: 2, columns: 2)
    let H = I2

    // Case 1: R = 0 -> Joseph equals standard
    let R0 = Z2
    var kfStd = KalmanFilter(stateEstimatePrior: x0, errorCovariancePrior: P0)
    var kfJos = kfStd
    let z = Matrix(vector: [1.0, -1.0])

    kfStd = kfStd.update(measurement: z, observationModel: H, covarienceOfObservationNoise: R0)
    kfJos = kfJos.update(measurement: z, observationModel: H, covarienceOfObservationNoise: R0, useJosephForm: true)

    #expect(kfStd.stateEstimatePrior.isApproximatelyEqual(to: kfJos.stateEstimatePrior))
    #expect(kfStd.errorCovariancePrior.isApproximatelyEqual(to: kfJos.errorCovariancePrior))

    // Case 2: R > 0 -> Joseph should keep covariance well-behaved (diagonals non-negative)
    let R = Matrix(grid: [0.001, 0.0, 0.0, 0.001], rows: 2, columns: 2)
    kfJos = KalmanFilter(stateEstimatePrior: x0, errorCovariancePrior: P0)
    kfJos = kfJos.update(measurement: z, observationModel: H, covarienceOfObservationNoise: R, useJosephForm: true)

    #expect(kfJos.errorCovariancePrior[0, 0] >= -1e-10)
    #expect(kfJos.errorCovariancePrior[1, 1] >= -1e-10)
  }

  @Test("Non-identity H and non-zero Q: predict grows covariance, update reduces it. Test")
  func nonIdentityHAndProcessNoise() async throws {
    // State dimension 2, measurement dimension 1
    let F = Matrix(grid: [1, 1, 0, 1], rows: 2, columns: 2) // simple constant-velocity model
    print("simple constant-velocity model:", F)
    let B = Matrix(rows: 2, columns: 2) // no control
    let u = Matrix(vector: [0.0, 0.0])

    let H = Matrix(grid: [1, 0], rows: 1, columns: 2) // measure position only
    let Q = Matrix(grid: [0.01, 0.0, 0.0, 0.01], rows: 2, columns: 2) // small process noise
    let R = Matrix(grid: [0.25], rows: 1, columns: 1) // measurement noise

    var kf = KalmanFilter(stateEstimatePrior: Matrix(vector: [0.0, 0.0]),
                          errorCovariancePrior: Matrix(grid: [1.0, 0.0, 0.0, 1.0], rows: 2, columns: 2))

    // Predict step should increase covariance roughly by Q contribution
    let P_before = kf.errorCovariancePrior
    kf = kf.predict(stateTransitionModel: F, controlInputModel: B, controlVector: u, covarianceOfProcessNoise: Q)
    print("kf.predict:\n", kf, "\n")
    let P_afterPredict = kf.errorCovariancePrior
    print("P_before:", P_before)
    print("P_afterPredict:", P_afterPredict)

    // Trace should increase after predict due to added uncertainty
    let traceBefore = P_before[0,0] + P_before[1,1]
    print("traceBefore:", traceBefore)
    let traceAfterPredict = P_afterPredict[0,0] + P_afterPredict[1,1]
    print("traceAfterPredict:", traceAfterPredict)
    #expect(traceAfterPredict > traceBefore)

    // Update with a measurement should reduce covariance
    let z = Matrix(grid: [1.0], rows: 1, columns: 1)
    kf = kf.update(measurement: z, observationModel: H, covarienceOfObservationNoise: R)
    let P_afterUpdate = kf.errorCovariancePrior
    let traceAfterUpdate = P_afterUpdate[0,0] + P_afterUpdate[1,1]
    print("traceAfterUpdate:", traceAfterUpdate, "\n")

    #expect(traceAfterUpdate < traceAfterPredict)
  }

  @Test("Joseph-form covariance remains symmetric within tolerance")
  func josephFormSymmetry() async throws {
    let I2 = Matrix(identityOfSize: 2)
    let F = I2
    let B = Matrix(rows: 2, columns: 2)
    let u = Matrix(vector: [0.0, 0.0])
    let H = I2
    let Q = Matrix(grid: [0.02, 0.0, 0.0, 0.02], rows: 2, columns: 2)
    let R = Matrix(grid: [0.1, 0.0, 0.0, 0.1], rows: 2, columns: 2)

    var kf = KalmanFilter(stateEstimatePrior: Matrix(vector: [0.0, 0.0]),
                          errorCovariancePrior: Matrix(grid: [1.0, 0.0, 0.0, 1.0], rows: 2, columns: 2))

    // One predict and update using Joseph form
    kf = kf.predict(stateTransitionModel: F, controlInputModel: B, controlVector: u, covarianceOfProcessNoise: Q)
    kf = kf.update(measurement: Matrix(vector: [0.5, -0.2]), observationModel: H, covarienceOfObservationNoise: R, useJosephForm: true)

    let P = kf.errorCovariancePrior
    let Pt = P.transposed
    #expect(P.isApproximatelyEqual(to: Pt, tol: 1e-8))
  }
}
