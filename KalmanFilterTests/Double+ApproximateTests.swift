//  KalmanFilter
//
//  Created by Don Sleeter on 11/2/25.
//  Copyright © 2025 Don Sleeter. All rights reserved.
//

import Foundation

extension Double {
    /// Returns true if the absolute difference between self and `other` is less than or equal to `tolerance`.
    /// - Parameters:
    ///   - other: The value to compare against.
    ///   - tolerance: The maximum allowed absolute difference.
    /// - Returns: Boolean indicating approximate equality within tolerance.
    func isApproximately(_ other: Double, tolerance: Double) -> Bool {
        return abs(self - other) <= tolerance
    }
}
