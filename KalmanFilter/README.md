
# README KalmanFilter

*  Created by Oleksii Dykan on 2016-10-11.
*  Copyright © 2016 Oleksii Dykan. All rights reserved.

## Goal: Update this project to use the latest and greatest platforms and Accelerate framework. 

Refactor and add tests. "Adopt the project" or become a project contributor on GitHub. 

```swift
import Foundation

/// Protocol defining the algebraic operations and properties required by the Kalman filter.
public protocol KalmanInput: Equatable {
    static func + (lhs: Self, rhs: Self) -> Self
    static func - (lhs: Self, rhs: Self) -> Self
    static func * (lhs: Self, rhs: Self) -> Self
    static func * (lhs: Double, rhs: Self) -> Self
    var transpose: Self { get }
    var inverse: Self { get }
}

/// Protocol representing a Kalman filter with predict and update methods.
public protocol KalmanFilterType {
    associatedtype Input: KalmanInput
    var stateEstimatePrior: Input { get }
    var errorCovariancePrior: Input { get }
    func predict(stateTransitionModel F: Input, controlInputModel B: Input, controlVector u: Input, covarianceOfProcessNoise Q: Input) -> Self
    func update(measurement z: Input, observationModel H: Input, covarienceOfObservationNoise R: Input) -> Self
}

/// The conventional Kalman filter implementation.
public struct KalmanFilter<Input: KalmanInput>: KalmanFilterType {
    public let stateEstimatePrior: Input
    public let errorCovariancePrior: Input

    public init(stateEstimatePrior: Input, errorCovariancePrior: Input) {
        self.stateEstimatePrior = stateEstimatePrior
        self.errorCovariancePrior = errorCovariancePrior
    }

    /// Predict step of the Kalman filter.
    public func predict(stateTransitionModel F: Input, controlInputModel B: Input, controlVector u: Input, covarianceOfProcessNoise Q: Input) -> KalmanFilter<Input> {
        let x_pred = F * stateEstimatePrior + B * u
        let P_pred = F * errorCovariancePrior * F.transpose + Q
        return KalmanFilter<Input>(stateEstimatePrior: x_pred, errorCovariancePrior: P_pred)
    }

    /// Update step of the Kalman filter.
    public func update(measurement z: Input, observationModel H: Input, covarienceOfObservationNoise R: Input) -> KalmanFilter<Input> {
        let y = z - H * stateEstimatePrior
        let S = H * errorCovariancePrior * H.transpose + R
        let K = errorCovariancePrior * H.transpose * S.inverse
        let x_upd = stateEstimatePrior + K * y
        let I = Input(identityOfSize: errorCovariancePrior.rows)
        let P_upd = (I - K * H) * errorCovariancePrior
        return KalmanFilter<Input>(stateEstimatePrior: x_upd, errorCovariancePrior: P_upd)
    }
}

/// Matrix implementation used as the typical backing type for Kalman filter state.
public struct Matrix: KalmanInput {
    public let rows: Int
    public let columns: Int
    private var grid: [Double]

    public init(rows: Int, columns: Int, repeatedValue: Double = 0.0) {
        self.rows = rows
        self.columns = columns
        self.grid = Array(repeating: repeatedValue, count: rows * columns)
    }

    public init(grid: [Double], rows: Int, columns: Int) {
        precondition(grid.count == rows * columns, "Grid size must match rows * columns")
        self.rows = rows
        self.columns = columns
        self.grid = grid
    }

    public init(vector: [Double]) {
        self.rows = vector.count
        self.columns = 1
        self.grid = vector
    }

    public subscript(row: Int, column: Int) -> Double {
        get {
            precondition(row < rows && column < columns, "Index out of range")
            return grid[(row * columns) + column]
        }
        set {
            precondition(row < rows && column < columns, "Index out of range")
            grid[(row * columns) + column] = newValue
        }
    }

    public static func identityOfSize(_ size: Int) -> Matrix {
        var result = Matrix(rows: size, columns: size)
        for i in 0..<size {
            result[i, i] = 1.0
        }
        return result
    }

    public static func + (lhs: Matrix, rhs: Matrix) -> Matrix {
        precondition(lhs.rows == rhs.rows && lhs.columns == rhs.columns, "Matrices must have same dimensions")
        var result = lhs
        for i in 0..<lhs.grid.count {
            result.grid[i] = lhs.grid[i] + rhs.grid[i]
        }
        return result
    }

    public static func - (lhs: Matrix, rhs: Matrix) -> Matrix {
        precondition(lhs.rows == rhs.rows && lhs.columns == rhs.columns, "Matrices must have same dimensions")
        var result = lhs
        for i in 0..<lhs.grid.count {
            result.grid[i] = lhs.grid[i] - rhs.grid[i]
        }
        return result
    }

    public static func * (lhs: Matrix, rhs: Matrix) -> Matrix {
        precondition(lhs.columns == rhs.rows, "Matrices not conformable for multiplication")
        var result = Matrix(rows: lhs.rows, columns: rhs.columns)
        for i in 0..<lhs.rows {
            for j in 0..<rhs.columns {
                var sum = 0.0
                for k in 0..<lhs.columns {
                    sum += lhs[i, k] * rhs[k, j]
                }
                result[i, j] = sum
            }
        }
        return result
    }

    public static func * (lhs: Double, rhs: Matrix) -> Matrix {
        var result = rhs
        for i in 0..<rhs.grid.count {
            result.grid[i] = lhs * rhs.grid[i]
        }
        return result
    }

    public var transpose: Matrix {
        var result = Matrix(rows: columns, columns: rows)
        for i in 0..<rows {
            for j in 0..<columns {
                result[j, i] = self[i, j]
            }
        }
        return result
    }

    public var inverse: Matrix {
        precondition(rows == columns, "Matrix must be square to invert")
        var A = self
        var I = Matrix.identityOfSize(rows)

        for i in 0..<rows {
            var maxEl = abs(A[i, i])
            var maxRow = i
            for k in i+1..<rows {
                if abs(A[k, i]) > maxEl {
                    maxEl = abs(A[k, i])
                    maxRow = k
                }
            }

            guard maxRow != i else {} // continue

            // Swap rows in A
            for k in 0..<rows {
                let tmpA = A[maxRow, k]
                A[maxRow, k] = A[i, k]
                A[i, k] = tmpA

                let tmpI = I[maxRow, k]
                I[maxRow, k] = I[i, k]
                I[i, k] = tmpI
            }
        }

        for i in 0..<rows {
            var diag = A[i, i]
            precondition(diag != 0, "Matrix is singular and cannot be inverted")
            for j in 0..<columns {
                A[i, j] = A[i, j] / diag
                I[i, j] = I[i, j] / diag
            }
            for k in 0..<rows {
                if k != i {
                    let factor = A[k, i]
                    for j in 0..<columns {
                        A[k, j] = A[k, j] - factor * A[i, j]
                        I[k, j] = I[k, j] - factor * I[i, j]
                    }
                }
            }
        }
        return I
    }
}

extension Matrix: Equatable {
    public static func == (lhs: Matrix, rhs: Matrix) -> Bool {
        return lhs.rows == rhs.rows && lhs.columns == rhs.columns && lhs.grid == rhs.grid
    }
}

```
## Notes by Don Sleeter, 7/30/2025
