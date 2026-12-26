// Phase 3 slow-state probe (the maintainer, 2026-12-14 12:30): the system's thermal state as apps see it,
// NSProcessInfo.thermalState: 0 nominal, 1 fair, 2 serious, 3 critical; plus low-power mode (0/1).
// Build: clang -fobjc-arc -O2 -framework Foundation thermalstate.m -o thermalstate
#import <Foundation/Foundation.h>
#include <stdio.h>

int main(void) {
    @autoreleasepool {
        NSProcessInfo *p = [NSProcessInfo processInfo];
        printf("%ld %d\n", (long) p.thermalState, p.lowPowerModeEnabled ? 1 : 0);
    }
    return 0;
}
