#ifndef SYNC_LOOP_HPP
#define SYNC_LOOP_HPP

#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "controller.hpp"
#include "io_base.hpp"
#include "realtime_loop.hpp"

// Only a reference is needed for the add() overload, and simulator.hpp drags
// in all of CasADi -- include it yourself if you want to add a Simulator.
class Simulator;

/**
 * @brief A participant in a SyncLoop that is not a Controller.
 *
 * Reference generators, trajectory players, data recorders, supervisors.
 * The three phases are called once per tick in the same lockstep as the
 * controllers, so ordering is a scheduling decision you make at setup:
 *
 *   - added *before* the controllers, a task's compute() can set up the
 *     references they are about to read;
 *   - added *after* them, its actuate() can read back the controls they
 *     just produced (Controller::u()) together with the measurements that
 *     produced them -- all belonging to one tick.
 */
class SyncTask
{
public:
    virtual ~SyncTask() = default;

    virtual void sense(int k) {}
    virtual void compute(int k) {}
    virtual void actuate(int k) {}
};

/**
 * @brief The plant side of a SyncLoop: hardware IO, or a simulator.
 *
 * acquire() publishes the measurements belonging to tick k; dispatch()
 * consumes the controls computed from them. SyncLoop ships adapters for
 * IOBase and Simulator; implement this directly for anything else.
 */
class SyncPlant
{
public:
    virtual ~SyncPlant() = default;

    virtual void acquire(int k) = 0;
    virtual void dispatch(int k) = 0;
    /// Bring the plant to a safe state and release it. Called by SyncLoop::stop().
    virtual void shutdown() {}
};

/**
 * @brief Drives a plant, a set of controllers and any number of tasks from
 *        ONE realtime thread, in strict phase order.
 *
 *     for each plant       : acquire(k)    -- one exchange, all measurements out
 *     for each participant : sense(k)      -- every controller reads the SAME tick
 *     for each participant : compute(k)    -- every controller computes
 *     for each participant : actuate(k)    -- every control written
 *     for each plant       : dispatch(k)   -- all controls handed over together
 *
 * Within a phase, participants run in registration order.
 *
 * This is the alternative to giving every controller its own thread and
 * letting SharedVectors carry data between them: the wiring is identical --
 * the same controllers, the same SharedVectors -- but the handoffs happen at
 * known points in a known order instead of whenever two threads happen to
 * meet. Periodic signals stay periodic, and there is no longer any reason to
 * run the IO faster than the controllers to paper over the jitter.
 *
 *     SyncLoop loop(dt * NS_PER_SEC, "drivetrain");
 *     loop.add(drivetrain_io)
 *         .add(controller_l)
 *         .add(controller_t)
 *         .add(controller_r);
 *
 *     drivetrain_io.initialize();
 *     loop.run_for(4.0, rt_enable);
 *
 * Controllers that are expensive enough to blow the cycle budget (MPC, neural
 * network inference) are better left on their own thread feeding a
 * SharedVector: mixing a SyncLoop with asynchronous participants is fine and
 * expected.
 */
class SyncLoop
{
public:
    explicit SyncLoop(double sampling_time_ns, const std::string &name = "Sync loop");
    ~SyncLoop();

    SyncLoop(const SyncLoop &) = delete;
    SyncLoop &operator=(const SyncLoop &) = delete;

    /// @name Registration
    /// `every`/`offset` run a participant on a sub-multiple of the loop rate:
    /// it is due on ticks k >= offset with (k - offset) % every == 0. A
    /// controller's own sampling time must equal `dt() * every`.
    /// @{
    SyncLoop &add(IOBase &io);
    SyncLoop &add(Simulator &simulator);
    SyncLoop &add(SyncPlant &plant);
    SyncLoop &add(Controller &controller, int every = 1, int offset = 0);
    SyncLoop &add(SyncTask &task, int every = 1, int offset = 0);
    /// @}

    /// Start the realtime thread. Returns false if the setup does not add up
    /// (nothing registered, or a controller whose sampling time disagrees
    /// with the loop), in which case nothing is started.
    bool start(bool rt_enable = false, int priority = 80,
               size_t stack_size = 0, size_t prefault_bytes = 0);

    /// start(), then block until `seconds` have passed, SIGINT arrives, or a
    /// participant calls request_stop(); then stop().
    void run_for(double seconds, bool rt_enable = false, int priority = 80,
                 size_t stack_size = 0, size_t prefault_bytes = 0);

    /// Block until SIGINT or request_stop(). Does not start or stop the loop.
    void wait();

    /// Stop the thread, zero every control, flush those zeros through the
    /// plant, and shut it down. Safe to call twice.
    void stop();

    /// Ask the loop to finish. Callable from inside a tick.
    void request_stop() { stop_requested_ = true; }
    bool stop_requested() const { return stop_requested_; }

    /// Run one tick's worth of phases, in order, without a realtime loop.
    /// Lets an external clock (an EtherCAT DC sync, a replay, a test) drive
    /// the loop instead of start().
    void tick_once(int k);

    /// Index of the tick currently running (or the last one that ran).
    int tick() const { return tick_; }
    double dt() const { return static_cast<double>(cycle_ns_) * 1e-9; }
    const std::string &name() const { return name_; }

    /// Plant exchanges performed after the loop stops, to get the zeroed
    /// controls out. Two by default: an EtherCAT frame is staged one cycle
    /// before the exchange that carries it.
    void set_shutdown_ticks(int n) { shutdown_ticks_ = n; }

private:
    struct Participant
    {
        Controller *controller = nullptr; // exactly one of these is set
        SyncTask *task = nullptr;
        int every = 1;
        int offset = 0;

        bool due(int k) const
        {
            return every <= 1 || (k >= offset && ((k - offset) % every) == 0);
        }
    };

    bool check_sampling_times() const;

    std::string name_;
    long cycle_ns_;
    int shutdown_ticks_ = 2;

    std::vector<SyncPlant *> plants_;
    std::vector<std::unique_ptr<SyncPlant>> owned_plants_; // adapters we created
    std::vector<Participant> participants_;

    RealtimeLoop rt_loop_;
    bool started_ = false;
    std::atomic<bool> stop_requested_{false};
    std::atomic<int> tick_{0};
};

#endif // SYNC_LOOP_HPP
