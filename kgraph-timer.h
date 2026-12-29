#ifndef KGRAPH_TIMER_H
#define KGRAPH_TIMER_H

#include <chrono>

namespace kgraph {
    class WallTimer {
        using Clock = std::chrono::steady_clock;
        Clock::time_point start = Clock::now();

    public:
        double seconds() const {
            return std::chrono::duration<double>(Clock::now() - start).count();
        }
    };
}

#endif
