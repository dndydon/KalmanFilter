# ACCELERATE_README: 
## Best Path Forward for Accelerate + LAPACK in Swift

***October 20, 2025***
Don Sleeter

Using Apple's Accelerate framework produces an issue:

* Accelerate + LAPACK in Swift: _*new function names*_ not available (as of Xcode 26/iOS 26)

***Summary***

* Apple has deprecated the legacy CLAPACK C interfaces for LAPACK in Accelerate (i.e., **dgetrf*_*(:)***,* **dgetri*_*(:)**_*,* **dgetrs*_*(:)).**
* Apple’s new recommended approach is to use the non-underscored names (dgetrf, dgetri, dgetrs) and to build with the compiler flag -DACCELERATE_NEW_LAPACK, on a recent SDK (iOS 16.4/macOS 13.3 or later). _But this doesn't work._

***Current Known Issue***

* As of Xcode 26 and iOS 26 SDK, the new LAPACK function names are not accessible from Swift—even with the correct build flag and setup.
* Only the legacy, underscore-suffixed functions are available to Swift (dgetrf*_***, etc.), and using them produces deprecation warnings.**
* This appears to be a limitation of the current Swift module import for Accelerate and not a project misconfiguration.

***Best Path Forward*** (I think)

1. Continue using the underscore-suffixed LAPACK functions in Swift for now 
  (e.g., **dgetrf*_*()***,* **dgetri*_*()**_*,* **dgetrs*_*()**).
   • Expect deprecation warnings for these because they are currently the only workaround for getting the project to build.
   • This workaround will ensure your code continues to compile and function, with the smallest maintenance cost while waiting for full Swift support of the new Accelerate LAPACK APIs.
2. Suppress deprecation warnings if necessary (use -Wno-deprecated-declarations), but it is typically best to leave warnings enabled.
3. Monitor Apple’s documentation and Xcode/SDK updates for any changes to the Swift Accelerate interface and migrate to the new APIs as soon as they become available.
4. Optionally, submit feedback to Apple (via Feedback Assistant) to request full Swift exposure of the new LAPACK APIs.

***Troubleshooting Checklist***

* Confirm -DACCELERATE_NEW_LAPACK is set in your build flags.
* Confirm you are targeting iOS 16.4/macOS 13.3 or later and using Xcode 14 or newer.
* Use only import Accelerate in Swift (no bridging headers needed for pure Swift).
* If the new APIs are not found, use the underscore versions until Apple resolves this limitation.
