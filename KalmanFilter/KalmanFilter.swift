//
//  KalmanFilter.swift
//  KalmanFilter
//
//  Created by Oleksii on 18/08/16.
//  Copyright © 2016 Oleksii Dykan. All rights reserved.
/// from: https://github.com/wearereasonablepeople/KalmanFilter
/// See: https://en.wikipedia.org/wiki/Kalman_filter
///

import Foundation

/**
 Conventional Kalman Filter
 */
public struct KalmanFilter<Input: KalmanInput>: KalmanFilterType {

  /// x̂_k|k-1
  public let stateEstimatePrior: Input

  /// P_k|k-1
  public let errorCovariancePrior: Input

  public init(stateEstimatePrior: Input, errorCovariancePrior: Input) {
    self.stateEstimatePrior = stateEstimatePrior
    self.errorCovariancePrior = errorCovariancePrior
  }

  /**
   Predict step in Kalman filter.

   - parameter stateTransitionModel: F_k
   - parameter controlInputModel: B_k
   - parameter controlVector: u_k
   - parameter covarianceOfProcessNoise: Q_k

   - returns: Another instance of Kalman filter with predicted x̂_k and P_k
   */
  public func predict(stateTransitionModel: Input,
                      controlInputModel: Input,
                      controlVector: Input,
                      covarianceOfProcessNoise: Input) -> KalmanFilter<Input> {

    #if DEBUG
    precondition(stateTransitionModel.columns == stateEstimatePrior.rows, "Shape mismatch: F.cols must equal x.rows")
    precondition(controlInputModel.columns == controlVector.rows, "Shape mismatch: B.cols must equal u.rows")
    precondition(stateTransitionModel.rows == errorCovariancePrior.rows && stateTransitionModel.columns == errorCovariancePrior.columns, "Shape mismatch: F must match P dimensions")
    #endif

    // predictedStateEstimate   x̂_k|k-1 = F_k * x̂_k-1|k-1 + B_k * u_k
    let predictedStateEstimate = stateTransitionModel * stateEstimatePrior + controlInputModel * controlVector

    // predictedEstimateCovariance    P_k|k-1 = F_k * P_k-1|k-1 * F_k^t + Q_k
    let predictedEstimateCovariance = stateTransitionModel * errorCovariancePrior * stateTransitionModel.transposed + covarianceOfProcessNoise

    return KalmanFilter(stateEstimatePrior: predictedStateEstimate,
                        errorCovariancePrior: predictedEstimateCovariance)
  }

  public func update(
    measurement z: Input,
    observationModel H: Input,
    covarienceOfObservationNoise R: Input
  ) -> KalmanFilter<Input> {
    return update(measurement: z,
                  observationModel: H,
                  covarienceOfObservationNoise: R,
                  useJosephForm: false)
  }

  /**
   Update step in Kalman filter. We update our prediction with the measurements that we make

   - parameter measurement: z_k
   - parameter observationModel: H_k
   - parameter covarienceOfObservationNoise: R_k

   - returns: Updated with the measurements version of Kalman filter with new x̂_k and P_k
   */
  public func update(
    measurement z: Input,
    observationModel H: Input,
    covarienceOfObservationNoise R: Input,
    useJosephForm: Bool = false
  ) -> KalmanFilter<Input> {

    #if DEBUG
    precondition(H.columns == stateEstimatePrior.rows, "Shape mismatch: H.cols must equal x.rows")
    precondition(H.rows == R.rows && H.rows == R.columns, "Shape mismatch: R must be square and match H rows")
    precondition(errorCovariancePrior.rows == errorCovariancePrior.columns, "P must be square")
    #endif

    // observationModelTransposed   H_k^t  We cache it improve performance
    let H_t = H.transposed

    // measurementResidual  ỹ_k = z_k - H_k * x̂_k|k-1
    let y = z - H * stateEstimatePrior

    // residualCovariance   S_k = H_k * P_k|k-1 * H_k^t + R_k
    let S = H * errorCovariancePrior * H_t + R

    // kalmanGain   K_k = P_k|k-1 * H_k^t * S_k^-1
    let K = errorCovariancePrior * H_t * S.inversed

    // posterioriStateEstimate    x̂_k|k = x̂_k|k-1 + K_k * ỹ_k
    let x_upd = stateEstimatePrior + K * y

    let I = Input.identityOfSize(errorCovariancePrior.rows)
    let KH = K * H
    let P_upd: Input
    if useJosephForm {
      let left = (I - KH)
      P_upd = left * errorCovariancePrior * left.transposed + K * R * K.transposed
    } else {
      P_upd = (I - KH) * errorCovariancePrior
    }

    return KalmanFilter<Input>(stateEstimatePrior: x_upd, errorCovariancePrior: P_upd)
  }

  public mutating func predictInPlace(stateTransitionModel: Input,
                                      controlInputModel: Input,
                                      controlVector: Input,
                                      covarianceOfProcessNoise: Input) {
    self = predict(stateTransitionModel: stateTransitionModel,
                   controlInputModel: controlInputModel,
                   controlVector: controlVector,
                   covarianceOfProcessNoise: covarianceOfProcessNoise)
  }

  public mutating func updateInPlace(measurement z: Input,
                                     observationModel H: Input,
                                     covarienceOfObservationNoise R: Input,
                                     useJosephForm: Bool = false) {
    self = update(measurement: z,
                  observationModel: H,
                  covarienceOfObservationNoise: R,
                  useJosephForm: useJosephForm)
  }
}
