//
//  Matrix.swift
//  KalmanFilterTest
//
//  Created by Oleksii on 20/06/16.
//  Copyright © 2016 Oleksii Dykan. All rights reserved.
//

import Foundation
import Accelerate


protocol MatrixInverting {
  var inversed: Matrix { get }
}

private extension Matrix {
  /// Perform LU factorization of a square matrix using LAPACK dgetrf.
  /// - Returns: Tuple (a, ipiv, info) where `a` holds the LU factors, `ipiv` pivot indices, and `info` is the LAPACK status.
  /// - Important: Requires Other Swift Flags: -DACCELERATE_NEW_LAPACK
  func luFactorized() -> (a: [Double], ipiv: [Int32], info: Int32) {
    assert(isSquare, "Matrix should be square")

    var a = grid
    let n: Int32 = Int32(rows)
    var lda: Int32 = n
    var info: Int32 = 0
    var ipiv = [Int32](repeating: 0, count: Int(n))

    a.withUnsafeMutableBufferPointer { aPtr in
      ipiv.withUnsafeMutableBufferPointer { ipivPtr in
        var m = n
        var nn = n
        var ldaLocal = lda

        // Accelerate.dgetrf(...)  this fails to see the symbol.

        // Deprecation warnings are the fallback for this project.

        #if ACCELERATE_NEW_LAPACK
        dgetrf_(&m, &nn, aPtr.baseAddress!, &ldaLocal, ipivPtr.baseAddress!, &info)
        // dgetrf() // doesn't compile
        #else
        preconditionFailure("Enable -DACCELERATE_NEW_LAPACK to use LAPACK dgetrf.")
        #endif
        lda = ldaLocal
      }
    }

    return (a, ipiv, info)
  }

  /// Solve A * X = B using an LU factorization produced by dgetrf, via LAPACK dgetrs.
  /// - Parameters:
  ///   - a: In/out buffer holding LU factors of A (from dgetrf).
  ///   - ipiv: Pivot indices from dgetrf.
  ///   - b: In/out buffer holding RHS B on input and solution X on output; shape n x nrhs.
  ///   - rhsColumns: Number of RHS columns (nrhs).
  /// - Returns: LAPACK info code; 0 means success.
  func luSolve(a: inout [Double], ipiv: inout [Int32], b: inout [Double], rhsColumns: Int) -> Int32 {
    var n: Int32 = Int32(rows)
    var nrhs: Int32 = Int32(rhsColumns)
    var lda: Int32 = n
    var ldb: Int32 = n
    var info: Int32 = 0
    var trans: Int8 = 78 /* 'N' */

    #if ACCELERATE_NEW_LAPACK
    a.withUnsafeMutableBufferPointer { aPtr in
      ipiv.withUnsafeMutableBufferPointer { ipivPtr in
        b.withUnsafeMutableBufferPointer { bPtr in
          dgetrs_(&trans, &n, &nrhs, aPtr.baseAddress!, &lda, ipivPtr.baseAddress!, bPtr.baseAddress!, &ldb, &info)
        }
      }
    }
    #else
    preconditionFailure("Enable -DACCELERATE_NEW_LAPACK to use LAPACK dgetrs.")
    #endif

    return info
  }
}

public struct Matrix: Equatable {
  // MARK: - Properties
  public let rows: Int, columns: Int
  public var grid: [Double]
  
  var isSquare: Bool {
    return rows == columns
  }
  
  // MARK: - Initialization
  
  /**
   Initialization of matrix with rows * columns
   size where all the elements are set to 0.0
   
   - parameter rows: number of rows in matrix
   - parameter columns: number of columns in matrix
   */
  public init(rows: Int, columns: Int) {
    let grid = Array(repeating: 0.0, count: rows * columns)
    self.init(grid: grid, rows: rows, columns: columns)
  }
  
  /**
   Initialization with grid that contains all the
   elements of matrix with given matrix size
   
   - parameter grid: array of matrix elements. **warning**
   Should be of rows * column size.
   - parameter rows: number of rows in matrix
   - parameter columns: number of columns in matrix
   */
  public init(grid: [Double], rows: Int, columns: Int) {
    assert(rows * columns == grid.count, "grid size should be rows * column size")
    self.rows = rows
    self.columns = columns
    self.grid = grid
  }
  
  /**
   Initialization of 
   [column vector](https://en.wikipedia.org/wiki/Row_and_column_vectors)
   with given array. Number of
   elements in array equals to number of rows in vector.
   
   - parameter vector: array with elements of vector
   */
  public init(vector: [Double]) {
    self.init(grid: vector, rows: vector.count, columns: 1)
  }
  
  /**
   Initialization of 
   [column vector](https://en.wikipedia.org/wiki/Row_and_column_vectors)
   with given number of rows. Every element is assign to 0.0
   
   - parameter size: vector size
   */
  public init(vectorOf size: Int) {
    self.init(rows: size, columns: 1)
  }
  
  /**
   Initialization of square matrix with given size. Number of
   elements in array equals to size * size. Every elements is
   assigned to 0.0
   
   - parameter size: number of rows and columns in matrix
   */
  public init(squareOfSize size: Int) {
    self.init(rows: size, columns: size)
  }
  
  /**
   Initialization of 
   [identity matrix](https://en.wikipedia.org/wiki/Identity_matrix)
   of given sizen
   
   - parameter size: number of rows and columns in identity matrix
   */
  public init(identityOfSize size: Int) {
    self.init(squareOfSize: size)
    for i in 0..<size {
      self[i, i] = 1
    }
  }
  
  /**
   Convenience initialization from 2D array
   
   - parameter array2d: 2D array representation of matrix
   */
  public init(_ array2d: [[Double]]) {
    self.init(grid: array2d.flatMap({$0}), rows: array2d.count, columns: array2d.first?.count ?? 0)
  }
  
  // MARK: - Public Methods
  /**
   Determines whether element exists at specified row and
   column
   
   - parameter row: row index of element
   - parameter column: column index of element
   - returns: bool indicating whether spicified indeces are valid
   */
  public func indexIsValid(forRow row: Int, column: Int) -> Bool {
    return row >= 0 && row < rows && column >= 0 && column < columns
  }
  
  public subscript(row: Int, column: Int) -> Double {
    get {
      assert(indexIsValid(forRow: row, column: column), "Index out of range")
      return grid[(row * columns) + column]
    }
    set {
      assert(indexIsValid(forRow: row, column: column), "Index out of range")
      grid[(row * columns) + column] = newValue
    }
  }
}

// MARK: - Equatable

public func == (lhs: Matrix, rhs: Matrix) -> Bool {
  return lhs.rows == rhs.rows && lhs.columns == rhs.columns && lhs.grid == rhs.grid
}

// MARK: -  Matrix as KalmanInput
extension Matrix: KalmanInput, MatrixInverting {
  /**
   [Transposed](https://en.wikipedia.org/wiki/Transpose)
   version of matrix
   
   Compexity: O(n^2)
   */
  public var transposed: Matrix {
    var resultMatrix = Matrix(rows: columns, columns: rows)
    let columnLength = resultMatrix.columns
    let rowLength = resultMatrix.rows
    grid.withUnsafeBufferPointer { xp in
      resultMatrix.grid.withUnsafeMutableBufferPointer { rp in
        vDSP_mtransD(xp.baseAddress!, 1, rp.baseAddress!, 1, vDSP_Length(rowLength), vDSP_Length(columnLength))
      }
    }
    return resultMatrix
  }
  
  /**
   Addition to Unit in form: **I - A**
   where **I** - is 
   [identity matrix](https://en.wikipedia.org/wiki/Identity_matrix) 
   and **A** - is self
   
   **warning** Only for square matrices
   
   Complexity: O(n ^ 2)
   */
  public var additionToUnit: Matrix {
    assert(isSquare, "Matrix should be square")
    return Matrix(identityOfSize: rows) - self
  }
  
  /**
   Inversed matrix if
   [it is invertible](https://en.wikipedia.org/wiki/Invertible_matrix)
   */
  public var inversed: Matrix {
    assert(isSquare, "Matrix must be square")

    #if !ACCELERATE_NEW_LAPACK
    preconditionFailure("Enable -DACCELERATE_NEW_LAPACK to use LAPACK dgetrf/dgetri.")
    #else
    if rows == 1 {
      return Matrix(grid: [1 / self[0, 0]], rows: 1, columns: 1)
    }

    var (a, ipiv, info) = luFactorized()
    precondition(info == 0, "LU factorization failed (info=\(info))")

    // Workspace query for dgetri
    let n: Int32 = Int32(rows)
    var lda: Int32 = n
    var lwork: Int32 = -1
    var wkopt = [Double](repeating: 0.0, count: 1)
    var info2: Int32 = 0

    a.withUnsafeMutableBufferPointer { aPtr in
      ipiv.withUnsafeMutableBufferPointer { ipivPtr in
        var nLocal = n
        var ldaLocal = lda
        var lworkLocal = lwork
        dgetri_(&nLocal, aPtr.baseAddress!, &ldaLocal, ipivPtr.baseAddress!, &wkopt, &lworkLocal, &info2)
        lwork = lworkLocal
        lda = ldaLocal
      }
    }
    precondition(info2 == 0, "Workspace query failed (info=\(info2))")

    lwork = max(1, Int32(wkopt[0]))
    var work = [Double](repeating: 0.0, count: Int(lwork))

    a.withUnsafeMutableBufferPointer { aPtr in
      ipiv.withUnsafeMutableBufferPointer { ipivPtr in
        var nLocal = n
        var ldaLocal = lda
        var lworkLocal = lwork
        dgetri_(&nLocal, aPtr.baseAddress!, &ldaLocal, ipivPtr.baseAddress!, &work, &lworkLocal, &info2)
        lwork = lworkLocal
        lda = ldaLocal
      }
    }
    precondition(info2 == 0, "Matrix inversion failed (info=\(info2))")

    return Matrix(grid: a, rows: rows, columns: rows)
    #endif
  }

  /// Solve the linear system A * X = B without explicitly forming the inverse.
  /// This is preferred over computing A^{-1} for numerical stability and performance.
  /// - Parameter B: Right-hand side matrix (n x k).
  /// - Returns: Solution X (n x k).
  public func solved(for B: Matrix) -> Matrix {
    assert(isSquare, "A must be square")
    assert(B.rows == rows, "B must have the same row count as A")

    #if !ACCELERATE_NEW_LAPACK
    preconditionFailure("Enable -DACCELERATE_NEW_LAPACK to use LAPACK dgetrf/dgetrs.")
    #else
    var (a, ipiv, info) = luFactorized()
    precondition(info == 0, "LU factorization failed (info=\(info))")

    var x = B.grid // in-place solution; shape: n x nrhs
    let status = luSolve(a: &a, ipiv: &ipiv, b: &x, rhsColumns: B.columns)
    precondition(status == 0, "LU solve failed (info=\(status))")

    return Matrix(grid: x, rows: B.rows, columns: B.columns)
    #endif
  }
  
  /**
   [Matrix determinant](https://en.wikipedia.org/wiki/Determinant)
   */
  public var determinant: Double {
    assert(isSquare, "Matrix should be square")
    var result = 0.0
    if rows == 1 {
      result = self[0, 0]
    } else {
      for i in 0..<rows {
        let sign = i % 2 == 0 ? 1.0 : -1.0
        result += sign * self[i, 0] * additionalMatrix(row: i, column: 0).determinant
      }
    }
    return result
  }
  
  public func additionalMatrix(row: Int, column: Int) -> Matrix {
    assert(indexIsValid(forRow: row, column: column), "Invalid arguments")
    var resultMatrix = Matrix(rows: rows - 1, columns: columns - 1)
    for i in 0..<rows {
      if i == row {
        continue
      }
      for j in 0..<columns {
        if j == column {
          continue
        }
        let resI = i < row ? i : i - 1
        let resJ = j < column ? j : j - 1
        resultMatrix[resI, resJ] = self[i, j]
      }
    }
    return resultMatrix
  }
  
  // MARK: - Private methods
  fileprivate func operate(with otherMatrix: Matrix, closure: (Double, Double) -> Double) -> Matrix {
    assert(rows == otherMatrix.rows && columns == otherMatrix.columns, "Matrices should be of equal size")
    var resultMatrix = Matrix(rows: rows, columns: columns)
    
    for i in 0..<rows {
      for j in 0..<columns {
        resultMatrix[i, j] = closure(self[i, j], otherMatrix[i, j])
      }
    }
    
    return resultMatrix
  }
  
  // MARK: - KalmanInput protocol additions
  public static func identityOfSize(_ size: Int) -> Matrix {
    return Matrix(identityOfSize: size)
  }
  public var rowsCount: Int {
    return rows
  }
}

/**
 Naive add matrices
 
 Complexity: O(n^2)
 */
public func + (lhs: Matrix, rhs: Matrix) -> Matrix {
  assert(lhs.rows == rhs.rows && lhs.columns == rhs.columns, "Matrices should be of equal size")
  var resultMatrix = Matrix(rows: lhs.rows, columns: lhs.columns)
  vDSP_vaddD(lhs.grid, vDSP_Stride(1), rhs.grid, vDSP_Stride(1), &resultMatrix.grid, vDSP_Stride(1), vDSP_Length(lhs.rows * lhs.columns))
  return resultMatrix
}

/**
 Naive subtract matrices
 
 Complexity: O(n^2)
 */
public func - (lhs: Matrix, rhs: Matrix) -> Matrix {
  assert(lhs.rows == rhs.rows && lhs.columns == rhs.columns, "Matrices should be of equal size")
  var resultMatrix = Matrix(rows: lhs.rows, columns: lhs.columns)
  vDSP_vsubD(rhs.grid, vDSP_Stride(1), lhs.grid, vDSP_Stride(1), &resultMatrix.grid, vDSP_Stride(1), vDSP_Length(lhs.rows * lhs.columns))
  return resultMatrix
}


/**
 Naive matrices multiplication
 
 Complexity: O(n^3)
 */
public func * (lhs: Matrix, rhs: Matrix) -> Matrix {
  assert(lhs.columns == rhs.rows, "Left matrix columns should be the size of right matrix's rows")
  var resultMatrix = Matrix(rows: lhs.rows, columns: rhs.columns)
  lhs.grid.withUnsafeBufferPointer { pa in
    rhs.grid.withUnsafeBufferPointer { pb in
      resultMatrix.grid.withUnsafeMutableBufferPointer { pc in
        vDSP_mmulD(pa.baseAddress!, 1,
                   pb.baseAddress!, 1,
                   pc.baseAddress!, 1,
                   vDSP_Length(lhs.rows),
                   vDSP_Length(rhs.columns),
                   vDSP_Length(lhs.columns))
      }
    }
  }
  return resultMatrix
}

// MARK: - Nice additional methods
public func * (lhs: Matrix, rhs: Double) -> Matrix {
  return Matrix(grid: lhs.grid.map({ $0*rhs }), rows: lhs.rows, columns: lhs.columns)
}

public func * (lhs: Double, rhs: Matrix) -> Matrix {
  return rhs * lhs
}

// MARK: - CustomStringConvertible for debug output
extension Matrix: CustomStringConvertible {
  public var description: String {
    var description = ""
    
    for i in 0..<rows {
      let contents = (0..<columns).map{"\(self[i, $0])"}.joined(separator: "\t")
      
      switch (i, rows) {
        case (0, 1):
          description += "(\t\(contents)\t)"
        case (0, _):
          description += "⎛\t\(contents)\t⎞"
        case (rows - 1, _):
          description += "⎝\t\(contents)\t⎠"
        default:
          description += "⎜\t\(contents)\t⎥"
      }
      
      description += "\n"
    }
    
    return description
  }
}

