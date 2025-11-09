//
//  KalmanFilterTests.swift
//  KalmanFilterTests
//
//  Created by Oleksii on 17/08/16.
//  Copyright © 2016 Oleksii Dykan. All rights reserved.
//

import Testing
@testable import KalmanFilter


@Suite("KalmanFilter 2D test")
struct KalmanFilter2DTests {

  @Test func testKalmanFilter2D() {
    let measurements = [1.0, 2.0, 3.0]
    let accuracy = 0.00001

    let x = Matrix(vector: [0, 0])
    let P = Matrix(grid: [1000, 0, 0, 1000], rows: 2, columns: 2)
    let B = Matrix(identityOfSize: 2)
    let u = Matrix(vector: [0, 0])
    let F = Matrix(grid: [1, 1, 0, 1], rows: 2, columns: 2)
    let H = Matrix(grid: [1, 0], rows: 1, columns: 2)
    let R = Matrix(grid: [1], rows: 1, columns: 1)
    let Q = Matrix(rows: 2, columns: 2)

    var kalmanFilter = KalmanFilter(stateEstimatePrior: x, errorCovariancePrior: P)

    for measurement in measurements {
      let z = Matrix(grid: [measurement], rows: 1, columns: 1)
      kalmanFilter = kalmanFilter.update(measurement: z, observationModel: H, covarienceOfObservationNoise: R)
      kalmanFilter = kalmanFilter.predict(stateTransitionModel: F, controlInputModel: B, controlVector: u, covarianceOfProcessNoise: Q)
    }

    let resultX = Matrix(vector: [3.9996664447958645, 0.9999998335552873])
    let resultP = Matrix(grid: [2.3318904241194827, 0.9991676099921091, 0.9991676099921067, 0.49950058263974184], rows: 2, columns: 2)

    #expect(kalmanFilter.stateEstimatePrior.rows == 2)
    #expect(kalmanFilter.stateEstimatePrior.columns == 1)
    #expect(kalmanFilter.errorCovariancePrior.rows == 2)
    #expect(kalmanFilter.errorCovariancePrior.columns == 2)

    #expect(kalmanFilter.errorCovariancePrior[0,0] > 0)
    #expect(kalmanFilter.errorCovariancePrior[1,1] > 0)

    #expect(kalmanFilter.stateEstimatePrior[0, 0].isApproximately(resultX[0, 0], tolerance: accuracy))
    #expect(kalmanFilter.stateEstimatePrior[1, 0].isApproximately(resultX[1, 0], tolerance: accuracy))
    #expect(kalmanFilter.errorCovariancePrior[0, 0].isApproximately(resultP[0, 0], tolerance: accuracy))
    #expect(kalmanFilter.errorCovariancePrior[0, 1].isApproximately(resultP[0, 1], tolerance: accuracy))
    #expect(kalmanFilter.errorCovariancePrior[1, 0].isApproximately(resultP[1, 0], tolerance: accuracy))
    #expect(kalmanFilter.errorCovariancePrior[1, 1].isApproximately(resultP[1, 1], tolerance: accuracy))
  }

}


@Suite("KalmanFilter 2D constant-velocity with 2D position measurements")
struct KalmanFilter2DPositionVelocityTests {

  @Test("Test short sequence 2D tracking scenario.")
  func trackDiagonalMotionWithNoise() throws {
    // Scenario: 2D constant-velocity tracking with 2D position-only measurements.
    // Educational goal: show that with a short sequence and moderate measurement noise, the
    // Kalman filter can exhibit a noticeable transient and require looser tolerances.
    // Model:
    //   - State: [x, vx, y, vy]^T, Δt = 1.0
    //   - F: constant-velocity transition
    //   - H: observes [x, y] (positions only; velocities are inferred)
    //   - R: measurement noise variance on x and y (here: moderately noisy)
    //   - Q: small process noise to avoid overconfidence
    // Why tolerances are relatively large here:
    //   - Short horizon = less averaging; early noisy measurements have outsized influence.
    //   - R > Q: we trust the motion model more than measurements, yielding smoother but laggier estimates.
    //   - Position-only observations mean velocity converges more slowly.
    // Tuning guidance:
    //   - Increase R to trust the model more (smoother, more lag).
    //   - Increase Q to trust measurements more (more responsive, potentially noisier).
    //   - Lower P0 if you have prior confidence to reduce transient error.
    // See the companion test `trackDiagonalMotionConvergesWithLongerSequence()` for a longer run
    // that demonstrates convergence to tighter tolerances.

    // State vector: [x, vx, y, vy]^T
    let dt = 1.0
    let F = Matrix(grid: [
      1, dt, 0,  0,
      0,  1, 0,  0,
      0,  0, 1, dt,
      0,  0, 0,  1
    ], rows: 4, columns: 4)

    // Control input: none
    let B = Matrix(identityOfSize: 4)
    let u = Matrix(vector: [0, 0, 0, 0])

    // Measurement: observe [x, y]
    let H = Matrix(grid: [
      1, 0, 0, 0,
      0, 0, 1, 0
    ], rows: 2, columns: 4)

    // Measurement noise (variance)
    let rPos = 2.0
    let R = Matrix(grid: [
      rPos, 0,
      0,    rPos
    ], rows: 2, columns: 2)

    // Process noise (small but non-zero): diagonal approximation
    let q = 1e-2
    let Q = Matrix(grid: [
      q, 0, 0, 0,
      0, q, 0, 0,
      0, 0, q, 0,
      0, 0, 0, q
    ], rows: 4, columns: 4)

    // Initial state and covariance
    let x0 = Matrix(vector: [0, 0, 0, 0])
    let P0 = Matrix(grid: [
      100, 0,   0,   0,
      0,   100, 0,   0,
      0,   0,   100, 0,
      0,   0,   0,   100
    ], rows: 4, columns: 4)

    var kf = KalmanFilter(stateEstimatePrior: x0, errorCovariancePrior: P0)
    print("KalmanFilter:", kf)

    // Deterministic noisy position measurements around a diagonal motion (vx = vy = 1)
    let measurements: [(Double, Double)] = [
      (0.2, -0.3),
      (1.9,  1.1),
      (1.8,  2.5),
      (3.2,  2.8),
      (4.1,  3.9),
      (5.2,  5.4)
    ]

    for (mx, my) in measurements {
      // Update with measurement z = [x_meas, y_meas]^T
      let z = Matrix(vector: [mx, my])
      kf = kf.update(measurement: z,
                     observationModel: H,
                     covarienceOfObservationNoise: R)

      // Predict next state
      kf = kf.predict(stateTransitionModel: F,
                      controlInputModel: B,
                      controlVector: u,
                      covarianceOfProcessNoise: Q)
      print("KF meas \(z):", kf)
    }

    print("KF final:", kf)

    // Expect near (5,5) with velocities near (1,1)
    // With this short horizon and R=2, the position estimate can be ~1 off the final true position.
    let tolPos = 1.35
    let tolVel = 0.4
    let x = kf.stateEstimatePrior
    #expect(x.rows == 4 && x.columns == 1)
    #expect(abs(x[0,0] - 5.0) < tolPos)   // position x
    #expect(abs(x[2,0] - 5.0) < tolPos)   // position y
    #expect(abs(x[1,0] - 1.0) < tolVel)   // velocity x
    #expect(abs(x[3,0] - 1.0) < tolVel)   // velocity y

    // Sanity: covariance should have decreased relative to the large prior
    let P = kf.errorCovariancePrior
    #expect(P[0,0] < 10 && P[2,2] < 10)
    #expect(P[1,1] < 10 && P[3,3] < 10)
  }

  @Test("Longer sequence demonstrates convergence with tighter tolerances")
  func trackDiagonalMotionConvergesWithLongerSequence() throws {
    // Scenario: same model as the short-horizon test, but with more measurements so the
    // filter has time to settle. This demonstrates that position and velocity estimates
    // tighten and allow stricter tolerances over a longer run.
    // Model recap:
    //   State: [x, vx, y, vy]^T, Δt = 1.0
    //   F: constant-velocity
    //   H: observes [x, y]
    //   R: moderate measurement noise (same as short test)
    //   Q: small process noise

    let dt = 1.0
    let F = Matrix(grid: [
      1, dt, 0,  0,
      0,  1, 0,  0,
      0,  0, 1, dt,
      0,  0, 0,  1
    ], rows: 4, columns: 4)

    let B = Matrix(identityOfSize: 4)
    let u = Matrix(vector: [0, 0, 0, 0])

    let H = Matrix(grid: [
      1, 0, 0, 0,
      0, 0, 1, 0
    ], rows: 2, columns: 4)

    let rPos = 2.0
    let R = Matrix(grid: [
      rPos, 0,
      0,    rPos
    ], rows: 2, columns: 2)

    let q = 1e-2
    let Q = Matrix(grid: [
      q, 0, 0, 0,
      0, q, 0, 0,
      0, 0, q, 0,
      0, 0, 0, q
    ], rows: 4, columns: 4)

    let x0 = Matrix(vector: [0, 0, 0, 0])
    let P0 = Matrix(grid: [
      100, 0,   0,   0,
      0,   100, 0,   0,
      0,   0,   100, 0,
      0,   0,   0,   100
    ], rows: 4, columns: 4)

    var kf = KalmanFilter(stateEstimatePrior: x0, errorCovariancePrior: P0)

    // Generate a longer set of noisy position measurements around a diagonal motion
    // with true velocity ~ (1, 1). We reuse the same noise scale but over 30 steps.
    // Deterministic sequence (no RNG) to keep the test stable: we pattern small deviations.
    var measurements: [(Double, Double)] = []
    for t in 0..<30 { // positions near (t, t)
      let tx = Double(t)
      let ty = Double(t)
      // Add a small deterministic pattern of noise that averages out over time
      let nx = ((t % 4 == 0) ? 0.2 : (t % 4 == 1) ? -0.3 : (t % 4 == 2) ? 0.1 : -0.2)
      let ny = ((t % 3 == 0) ? -0.2 : (t % 3 == 1) ? 0.3 : -0.1)
      measurements.append((tx + nx, ty + ny))
    }

    for (mx, my) in measurements {
      let z = Matrix(vector: [mx, my])
      kf = kf.update(measurement: z,
                     observationModel: H,
                     covarienceOfObservationNoise: R)
      kf = kf.predict(stateTransitionModel: F,
                      controlInputModel: B,
                      controlVector: u,
                      covarianceOfProcessNoise: Q)
    }

    // After 30 steps, we expect the state to be near (29, 29) with velocities near (1, 1).
    // Because the filter has had time to settle, we can assert tighter tolerances than in the
    // short-horizon test. These are intentionally stricter to illustrate convergence.
    let tolPos = 1.2
    let tolVel = 0.15
    let x = kf.stateEstimatePrior
    #expect(x.rows == 4 && x.columns == 1)
    #expect(abs(x[0,0] - 29.0) < tolPos)   // position x
    #expect(abs(x[2,0] - 29.0) < tolPos)   // position y
    #expect(abs(x[1,0] - 1.0) < tolVel)    // velocity x
    #expect(abs(x[3,0] - 1.0) < tolVel)    // velocity y

    // Sanity: covariance should be much smaller than the large prior
    let P = kf.errorCovariancePrior
    #expect(P[0,0] < 2 && P[2,2] < 2)
    #expect(P[1,1] < 2 && P[3,3] < 2)
  }

  @Test("Position-only on X axis; Y unobserved evolves via model")
  func trackOnlyXMeasurementsYUnobserved() throws {
    // Model: State [x, vx, y, vy]^T, dt = 1.0. Observe only x.
    let dt = 1.0
    let F = Matrix(grid: [
      1, dt, 0,  0,
      0,  1, 0,  0,
      0,  0, 1, dt,
      0,  0, 0,  1
    ], rows: 4, columns: 4)

    let B = Matrix(identityOfSize: 4)
    let u = Matrix(vector: [0, 0, 0, 0])

    // Observe only x
    let Hx = Matrix(grid: [
      1, 0, 0, 0
    ], rows: 1, columns: 4)

    // Measurement noise on x
    let rX = 1.5
    let R = Matrix(grid: [ rX ], rows: 1, columns: 1)

    let q = 1e-2
    let Q = Matrix(grid: [
      q, 0, 0, 0,
      0, q, 0, 0,
      0, 0, q, 0,
      0, 0, 0, q
    ], rows: 4, columns: 4)

    let x0 = Matrix(vector: [0, 0, 0, 0])
    let P0 = Matrix(grid: [
      100, 0,   0,   0,
      0,   100, 0,   0,
      0,   0,   100, 0,
      0,   0,   0,   100
    ], rows: 4, columns: 4)

    var kf = KalmanFilter(stateEstimatePrior: x0, errorCovariancePrior: P0)

    // True motion: roughly along x with vx ~ 1.0; y stays near 0 but is unobserved.
    // Deterministic measurements for x only.
    let xMeasurements: [Double] = [
      0.1, 1.2, 1.9, 3.1, 4.0, 4.9, 6.2, 6.9, 8.1, 9.0
    ]

    for mx in xMeasurements {
      let z = Matrix(vector: [mx])
      kf = kf.update(measurement: z, observationModel: Hx, covarienceOfObservationNoise: R)
      kf = kf.predict(stateTransitionModel: F, controlInputModel: B, controlVector: u, covarianceOfProcessNoise: Q)
    }

    let x = kf.stateEstimatePrior
    #expect(x.rows == 4 && x.columns == 1)

    // We expect x ~ last time index (≈ 9), vx ~ 1.0; y is unobserved and should remain near 0 with larger uncertainty.
    let tolPosX = 1.0
    let tolVelX = 0.3
    #expect(abs(x[0,0] - 9.0) < tolPosX)
    #expect(abs(x[1,0] - 1.0) < tolVelX)

    // y not observed: state may drift minimally from model; ensure it's not exploding and covariance remains larger than x's.
    let P = kf.errorCovariancePrior
    #expect(P[2,2] > P[0,0])
    #expect(P[3,3] > P[1,1])
    #expect(abs(x[2,0]) < 2.5) // stays bounded near 0
  }

  @Test("Predict-only propagation without measurements inflates uncertainty")
  func predictOnlyNoMeasurements() throws {
    // Model: State [x, vx, y, vy]^T, dt = 1.0. No updates, just predictions.
    let dt = 1.0
    let F = Matrix(grid: [
      1, dt, 0,  0,
      0,  1, 0,  0,
      0,  0, 1, dt,
      0,  0, 0,  1
    ], rows: 4, columns: 4)

    let B = Matrix(identityOfSize: 4)
    let u = Matrix(vector: [0, 0, 0, 0])

    let q = 5e-2 // slightly larger to emphasize inflation
    let Q = Matrix(grid: [
      q, 0, 0, 0,
      0, q, 0, 0,
      0, 0, q, 0,
      0, 0, 0, q
    ], rows: 4, columns: 4)

    let x0 = Matrix(vector: [0, 1, 0, 1]) // moving along diagonal
    let P0 = Matrix(grid: [
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1
    ], rows: 4, columns: 4)

    var kf = KalmanFilter(stateEstimatePrior: x0, errorCovariancePrior: P0)

    // Predict forward N steps with no measurements
    let steps = 20
    for _ in 0..<steps {
      kf = kf.predict(stateTransitionModel: F, controlInputModel: B, controlVector: u, covarianceOfProcessNoise: Q)
    }

    let x = kf.stateEstimatePrior
    // Expected nominal position near (20, 20) with velocities near (1, 1)
    #expect(abs(x[0,0] - 20.0) < 0.6)
    #expect(abs(x[2,0] - 20.0) < 0.6)
    #expect(abs(x[1,0] - 1.0) < 0.2)
    #expect(abs(x[3,0] - 1.0) < 0.2)

    // Uncertainty should have increased relative to initial P0
    let P = kf.errorCovariancePrior
    #expect(P[0,0] > 1 && P[2,2] > 1)
    #expect(P[1,1] > 1 && P[3,3] > 1)
  }

  @Test("Rocket altitude-only measurements with unknown velocity; detect apogee time") func rocketAltitudeOnlyApogeeDetection() throws {
    // State: [h, v]^T (altitude, vertical velocity) with constant acceleration model (gravity), dt = 0.1s
    // We simulate a simple flight: initial upward velocity, gravity pulling down, with noisy altitude measurements.
    // Goal: filter estimates and detect apogee (v ≈ 0 crossing from + to -) near the true time.

    let dt = 0.1

    // State transition with constant acceleration modeled via control input u = [g], B maps g to state.
    // x_k+1 = F x_k + B u + w, with u = [g], g = -9.81 m/s^2.
    let F = Matrix(grid: [
      1, dt,
      0,  1
    ], rows: 2, columns: 2)

    // Control: acceleration influence on altitude via 0.5*dt^2 and on velocity via dt
    let B = Matrix(grid: [
      0.5*dt*dt,
      dt
    ], rows: 2, columns: 1)

    let g = -9.81
    let u = Matrix(vector: [g])

    // Observe altitude only
    let H = Matrix(grid: [1, 0], rows: 1, columns: 2)

    // Measurement noise (altimeter), process noise (small to moderate)
    let rAlt = 4.0
    let R = Matrix(grid: [rAlt], rows: 1, columns: 1)

    let q = 1e-2
    let Q = Matrix(grid: [
      q, 0,
      0, q
    ], rows: 2, columns: 2)

    // Initial conditions: launch from 0 m, unknown velocity (wide prior)
    let x0 = Matrix(vector: [0.0, 50.0]) // initial guess velocity 50 m/s upward

    let cvPrior = [10.0, 40.0]  // DDS variable
    let P0 = Matrix(grid: [
      cvPrior[0], 0,
      0, cvPrior[1]
    ], rows: 2, columns: 2)

    var kf = KalmanFilter(stateEstimatePrior: x0, errorCovariancePrior: P0)

    // Simulate true trajectory for T seconds with gravity and no drag; altitude cannot go below 0
    let T = 12.0
    let steps = Int(T / dt)
    var trueH = 0.0
    var trueV = 60.0 // true initial velocity (slightly different from prior)

    var apogeeStepTrue: Int? = nil
    var measurements: [Double] = []
    for k in 0..<steps {
      // Update true state
      trueH = max(0.0, trueH + trueV*dt + 0.5*g*dt*dt)
      trueV = trueV + g*dt
      if apogeeStepTrue == nil && trueV < 0 { apogeeStepTrue = k }

      // Deterministic pseudo-noise pattern for stability
      let noise = ((k % 5 == 0) ? 1.5 : (k % 5 == 1) ? -1.0 : (k % 5 == 2) ? 0.5 : (k % 5 == 3) ? -0.7 : 0.2)
      let meas = trueH + noise
      measurements.append(meas)
    }
    print(measurements.map { String(format: "%.6g", $0) }.joined(separator: ", "))

    // Run filter
    var apogeeStepEstimated: Int? = nil
    for k in 0..<steps {
      let z = Matrix(vector: [measurements[k]])
      kf = kf.update(measurement: z, observationModel: H, covarienceOfObservationNoise: R)
      kf = kf.predict(stateTransitionModel: F, controlInputModel: B, controlVector: u, covarianceOfProcessNoise: Q)

      // Apogee detection: detect when velocity estimate crosses from positive to negative.
      let v = kf.stateEstimatePrior[1,0]
      if apogeeStepEstimated == nil && v < 0 { apogeeStepEstimated = k }
    }

    // Validate apogee detection within reasonable tolerance (a few steps)
    let trueA = apogeeStepTrue ?? steps/2
    let estA = apogeeStepEstimated ?? steps/2

    // With dt = 0.1s, a tolerance of ~6 steps (0.6s) is reasonable given noise and model mismatch.
    #expect(abs(Double(estA - trueA)) <= 6)

    // Also check that final altitude estimate is non-negative and velocity is downward.
    let x = kf.stateEstimatePrior
    #expect(x[0,0] >= 0)
    #expect(x[1,0] < 0)

    // Covariance should have decreased from prior
    let P = kf.errorCovariancePrior
    #expect(P[0,0] < cvPrior[0] * 0.05) // less than 5% of original cv?
    #expect(P[1,1] < cvPrior[1] * 0.01) // less than 1% of original cv?
    print("kf.errorCovariancePrior:", P[0,0], P[1,1])
  }
}

