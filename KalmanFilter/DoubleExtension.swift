//
//  DoubleExtension.swift
//  KalmanFilterTest
//
//  Created by Oleksii on 20/06/16.
//  Copyright © 2016 Oleksii Dykan. All rights reserved.
//

import Foundation

// MARK: Double as Kalman input
extension Double: KalmanInput {
  public var transposed: Double {
    return self
  }

  public var inversed: Double {
    return 1 / self
  }

  public var additionToUnit: Double {
    return 1 - self
  }

  // to conform to KalmanInput
  public static func identityOfSize(_ size: Int) -> Double {
    return 1.0
  }

  // to conform to KalmanInput
  public var rows: Int {
    return 1
  }
}
