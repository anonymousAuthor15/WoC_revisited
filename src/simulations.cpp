// C++17 simulation engine for the replication.
#include <memory>
#include <utility>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

class ProgressBar {
    using Clock = std::chrono::steady_clock;
    const std::string label;
    const std::size_t total;
    std::mutex mutex;
    std::size_t completed = 0;
    Clock::time_point last_draw;

    void draw(Clock::time_point now) {
        constexpr std::size_t width = 32;
        const double fraction = static_cast<double>(completed) / total;
        const auto filled = static_cast<std::size_t>(width * fraction);
        std::ostringstream line;
        line << '\r' << label << " |" << std::string(filled, '#')
             << std::string(width - filled, '-') << "| "
             << completed << '/' << total << " (" << std::fixed
             << std::setprecision(1) << 100 * fraction << "%)";
        std::cout << line.str() << std::flush;
        last_draw = now;
    }

public:
    ProgressBar(std::string label, std::size_t total) : label(std::move(label)), total(total) {
        if (total) draw(Clock::now());
    }

    ~ProgressBar() {
        if (total) std::cout << std::endl;
    }

    void advance(std::size_t count = 1) {
        std::lock_guard<std::mutex> lock(mutex);
        completed += count;
        const auto now = Clock::now();
        if (completed == total || now - last_draw >= std::chrono::milliseconds(150))
            draw(now);
    }
};

// Minimal protocol-3 pickle writer. Arrays are serialized as
// numpy.frombuffer(bytes, '<f8'), then copied to produce writable, owned arrays.
// Stream one record at a time: do not retain 200 trajectories in memory.
class Pickle {
    std::ofstream out;
    bool dataframe;
    void byte(unsigned char v) { out.put(static_cast<char>(v)); }
    void u32(std::uint32_t n) {
        for (int i = 0; i < 4; ++i) byte(static_cast<unsigned char>(n >> (8 * i)));
    }
    void global(const char* module, const char* name) {
        byte('c'); out << module << '\n' << name << '\n';
    }
public:
    explicit Pickle(const fs::path& path, bool dataframe = false)
        : out(path, std::ios::binary), dataframe(dataframe) {
        if (!out) throw std::runtime_error("Cannot open " + path.string());
        out.exceptions(std::ios::badbit | std::ios::failbit);
        byte(0x80); byte(3);  // PROTO 3
        if (dataframe) global("pandas", "DataFrame");
        byte(']');            // EMPTY_LIST
    }
    void string(const std::string& s) {
        if (s.size() > UINT32_MAX) throw std::runtime_error("String too large");
        byte('X'); u32(static_cast<std::uint32_t>(s.size())); out.write(s.data(), s.size());
    }
    void integer(std::size_t v) {
        if (v > INT32_MAX) throw std::runtime_error("Integer exceeds pickle BININT range");
        byte('J'); u32(static_cast<std::uint32_t>(v));
    }
    void number(double v) {
        std::uint64_t bits;
        std::memcpy(&bits, &v, sizeof bits);
        byte('G');  // BINFLOAT is big-endian
        for (int i = 7; i >= 0; --i) byte(static_cast<unsigned char>(bits >> (8 * i)));
    }
    void array(const std::vector<double>& a) {
        static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
                      "Requires IEEE-754 binary64");
        const auto bytes = a.size() * sizeof(double);
        if (bytes > UINT32_MAX) throw std::runtime_error("Array exceeds protocol-3 byte limit");
        // getattr(numpy.frombuffer(raw_bytes, '<f8'), 'copy')()
        global("builtins", "getattr");
        global("numpy", "frombuffer");
        byte('B'); u32(static_cast<std::uint32_t>(bytes));  // BINBYTES
        const std::uint16_t one = 1;
        if (*reinterpret_cast<const unsigned char*>(&one) == 1) {
            out.write(reinterpret_cast<const char*>(a.data()), bytes);
        } else {
            for (double v : a) {
                std::uint64_t bits;
                std::memcpy(&bits, &v, sizeof bits);
                for (int i = 0; i < 8; ++i) byte(static_cast<unsigned char>(bits >> (8 * i)));
            }
        }
        string("<f8"); byte(0x86); byte('R');  // TUPLE2, REDUCE (frombuffer)
        string("copy"); byte(0x86); byte('R'); // getattr(..., 'copy')
        byte(')'); byte('R');                 // EMPTY_TUPLE, REDUCE (copy)
    }
    void begin_record() { byte('}'); byte('('); }
    void end_record() { byte('u'); byte('a'); } // SETITEMS, APPEND
    void finish() {
        if (dataframe) { byte(0x85); byte('R'); } // TUPLE1, REDUCE
        byte('.');
        out.close();
    }
};

class RunningMedian {
    std::vector<double> lower, upper;
public:
    explicit RunningMedian(std::size_t n) {
        lower.reserve(n / 2 + 2); upper.reserve(n / 2 + 2);
    }
    void clear() { lower.clear(); upper.clear(); }
    double add(double x) {
        if (lower.empty() || x <= lower.front()) {
            lower.push_back(x); std::push_heap(lower.begin(), lower.end());
        } else {
            upper.push_back(x); std::push_heap(upper.begin(), upper.end(), std::greater<double>());
        }
        if (lower.size() > upper.size() + 1) {
            std::pop_heap(lower.begin(), lower.end());
            upper.push_back(lower.back()); lower.pop_back();
            std::push_heap(upper.begin(), upper.end(), std::greater<double>());
        } else if (upper.size() > lower.size()) {
            std::pop_heap(upper.begin(), upper.end(), std::greater<double>());
            lower.push_back(upper.back()); upper.pop_back();
            std::push_heap(lower.begin(), lower.end());
        }
        return lower.size() > upper.size() ? lower.front() : (lower.front() + upper.front()) / 2;
    }
};

// First 1-based timestep after the final violation of the tolerance band
// around the final signal. Returns 1 if the entire trajectory is in-band.
// This deliberately uses the final signal for BOTH mean and median, matching
// the active (first return) definition in the notebook, not the dead 0.5 branch.
inline std::size_t last_update(const std::vector<double>& seq, double tolerance) {
    for (std::size_t i = seq.size() - 1; i > 0; --i)
        if (std::abs(seq[i - 1] - seq.back()) > tolerance) return i + 1;
    return 1;
}


namespace convergence {

struct Options {
    std::size_t users = 100000, sims = 1000, pool_size = 0;
    unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    std::uint64_t seed = 123;
    double median_tol = 0.0, mean_tol = 0.01;
    fs::path out = "src/data/figure4";
    bool votes = true, overwrite = false, summary_only = false;
};

struct Setting { bool median; double c, lambda; std::size_t index; };

std::string filename(const Setting& s) {
    std::ostringstream name;
    name << "sim_" << (s.median ? "median" : "mean") << "_c"
         << std::fixed << std::setprecision(2) << s.c << "_lambda" << s.lambda << ".pkl";
    return name.str();
}

void run_setting(const Options& opt, const Setting& s, ProgressBar& progress) {
    const fs::path target = opt.out / filename(s);
    if (!opt.overwrite && fs::exists(target))
        throw std::runtime_error("Refusing to replace " + target.string() + "; use --overwrite");
    const fs::path partial = target.string() + ".partial";
    if (fs::exists(partial))
        throw std::runtime_error("Partial output already exists: " + partial.string());

    // One finite pool per setting; all runs sample WITH replacement from it.
    std::mt19937_64 rng(opt.seed + s.index);
    std::normal_distribution<double> normal(0.5, 0.2);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::uniform_int_distribution<std::size_t> pick(0, opt.pool_size - 1);
    std::vector<double> data(opt.pool_size);
    for (auto& x : data) x = normal(rng);
    std::vector<double> results(opt.users), votes(opt.votes ? opt.users : 0);
    RunningMedian heaps(s.median ? opt.users : 0);
    const double tolerance = s.median ? opt.median_tol : opt.mean_tol;
    Pickle pkl(partial);
    for (std::size_t k = 0; k < opt.sims; ++k) {
        heaps.clear();
        double signal = 0;
        for (std::size_t t = 0; t < opt.users; ++t) {
            double vote;
            if (t < 3) {
                vote = data[pick(rng)];
            } else if (uniform(rng) < s.c) {
                vote = signal; // No need to sample a latent belief for copying.
            } else {
                vote = s.lambda * signal + (1 - s.lambda) * data[pick(rng)];
            }
            signal = s.median ? heaps.add(vote)
                             : (t == 0 ? vote : (signal * static_cast<double>(t) + vote) / (t + 1));
            results[t] = signal;
            if (opt.votes) votes[t] = vote;
        }
        pkl.begin_record();
        if (!opt.summary_only) { pkl.string("results"); pkl.array(results); }
        pkl.string("users"); pkl.integer(opt.users);
        if (opt.votes) { pkl.string("votes"); pkl.array(votes); }
        pkl.string("last_update"); pkl.integer(last_update(results, tolerance));
        pkl.string("last_update_exact"); pkl.integer(last_update(results, 0));
        pkl.string("tolerance"); pkl.number(tolerance);
        pkl.string("statistic"); pkl.string(s.median ? "median" : "mean");
        pkl.string("c"); pkl.number(s.c);
        pkl.string("lambda"); pkl.number(s.lambda);
        pkl.string("run"); pkl.integer(k);
        pkl.end_record();
        progress.advance();
    }
    pkl.finish();
    if (opt.overwrite && fs::exists(target)) fs::remove(target);
    fs::rename(partial, target);
}

std::uint64_t parse_uint(const std::string& value) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("Expected unsigned integer, got: " + value);
    std::size_t used = 0;
    const auto result = std::stoull(value, &used);
    if (used != value.size()) throw std::runtime_error("Invalid integer: " + value);
    return result;
}

int run(int argc, char** argv) {
    try {
        Options opt;
        for (int i = 1; i < argc; ++i) {
            const std::string key = argv[i];
            if (key == "--help") {
                std::cout << "Options: --users N --sims N --pool-size N --threads N --seed N\n"
                          << "         --median-tol X --mean-tol X --out DIR --no-votes --overwrite\n"
                          << "Defaults: users=100000 sims=1000 pool-size=users seed=123\n"
                          << "          median-tol=0 mean-tol=0.01 out=src/data/figure4\n"
                          << "32 settings. Use --summary-only to store convergence times only.\n";
                return 0;
            }
            if (key == "--summary-only") { opt.summary_only = true; opt.votes = false; continue; }
            if (key == "--no-votes") { opt.votes = false; continue; }
            if (key == "--overwrite") { opt.overwrite = true; continue; }
            if (++i >= argc) throw std::runtime_error("Missing value for " + key);
            const std::string val = argv[i];
            if (key == "--users") opt.users = parse_uint(val);
            else if (key == "--sims") opt.sims = parse_uint(val);
            else if (key == "--pool-size") opt.pool_size = parse_uint(val);
            else if (key == "--threads") {
                auto n = parse_uint(val);
                if (n > 32) throw std::runtime_error("--threads must be between 1 and 32");
                opt.threads = static_cast<unsigned>(n);
            } else if (key == "--seed") opt.seed = parse_uint(val);
            else if (key == "--out") opt.out = fs::path(val);
            else if (key == "--median-tol" || key == "--mean-tol") {
                std::size_t used;
                const double n = std::stod(val, &used);
                if (used != val.size() || !std::isfinite(n) || n < 0)
                    throw std::runtime_error("Tolerance must be finite and nonnegative");
                (key == "--median-tol" ? opt.median_tol : opt.mean_tol) = n;
            } else throw std::runtime_error("Unknown option " + key);
        }
        if (!opt.pool_size) opt.pool_size = opt.users;
        if (opt.users < 3 || opt.users > INT32_MAX || !opt.sims || !opt.threads)
            throw std::runtime_error("Require 3 <= users <= 2147483647, sims > 0, threads > 0");
        // Preflight every path before starting any worker.
        std::vector<Setting> jobs;
        for (bool median : {false, true})
            for (double c : {0.0, 0.15, 0.30, 0.45})
                for (double lambda : {0.0, 0.2, 0.5, 0.8})
                    jobs.push_back({median, c, lambda, jobs.size()});
        fs::create_directories(opt.out);
        for (const auto& s : jobs) {
            const auto target = opt.out / filename(s);
            if ((!opt.overwrite && fs::exists(target)) || fs::exists(target.string() + ".partial"))
                throw std::runtime_error("Output already exists: " + target.string());
        }
        const auto start = std::chrono::steady_clock::now();
        std::atomic<std::size_t> next{0};
        std::atomic<bool> failed{false};
        std::mutex status;
        std::exception_ptr error;
        std::vector<std::thread> workers;
        opt.threads = std::min<unsigned>(opt.threads, static_cast<unsigned>(jobs.size()));
        std::cout << "Running " << jobs.size() << " settings with " << opt.threads << " threads\n";
        {
            ProgressBar progress("Convergence runs", jobs.size() * opt.sims);
            for (unsigned i = 0; i < opt.threads; ++i) {
                workers.emplace_back([&] {
                    try {
                        while (!failed) {
                            const auto j = next.fetch_add(1);
                            if (j >= jobs.size()) break;
                            run_setting(opt, jobs[j], progress);
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> lock(status);
                        if (!error) error = std::current_exception();
                        failed = true;
                    }
                });
            }
            for (auto& worker : workers) worker.join();
            if (error) std::rethrow_exception(error);
        }
        std::cout << "Finished in " << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                  << " seconds. Output: " << fs::absolute(opt.out).string() << '\n';
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

}

namespace empirical {

struct Task {
    std::string domain;
    int id;
    double copying, lambda, truth, sigma;
    std::vector<double> answers;
};

const std::vector<std::pair<std::string, std::string>> methods{
    {"control", "mean"}, {"control", "median"}, {"consensus", "mean"},
    {"consensus", "median"}, {"consensus_fix", "median"}
};

std::vector<Task> read_tasks(const fs::path& path) {
    std::ifstream input(path);
    std::vector<Task> tasks;
    Task task;
    std::size_t count;
    while (input >> task.domain >> task.id >> task.copying >> task.lambda >>
           task.truth >> task.sigma >> count) {
        task.answers.resize(count);
        for (auto& answer : task.answers)
            if (!(input >> answer) || !std::isfinite(answer))
                throw std::runtime_error("Invalid control answer");
        if (count < 2 || !std::isfinite(task.truth) || !std::isfinite(task.sigma) ||
            task.sigma <= 0 || !(task.copying >= 0 && task.copying <= 1) ||
            !(task.lambda >= 0 && task.lambda <= 1))
            throw std::runtime_error("Invalid task parameters for " + std::to_string(task.id));
        tasks.push_back(task);
    }
    if (!input.eof() || tasks.empty()) throw std::runtime_error("Invalid task input");
    return tasks;
}

void simulate(const Task& task, std::size_t method, std::size_t users, std::size_t reps,
              const std::vector<std::size_t>& checkpoints, const fs::path& out,
              std::uint32_t seed, bool wait_for_non_copiers, bool full_trajectories,
              ProgressBar& progress) {
    const auto& [condition, statistic] = methods[method];
    const bool median = statistic == "median";
    const bool corrected = condition == "consensus_fix";
    const bool historical = condition == "consensus";
    const bool fixed_arrivals = corrected && !wait_for_non_copiers;
    if (corrected && wait_for_non_copiers && task.copying == 1 && users > 3)
        throw std::runtime_error("No corrected vote for task " + std::to_string(task.id));
    const auto directory = out / task.domain / std::to_string(task.id);
    fs::create_directories(directory);
    const auto name = std::to_string(users) + "_" + condition + "_" + statistic;
    const auto raw = directory / ("full_results_" + name + ".pkl");
    const auto finals = directory / ("checkpoint_errors_" + name + ".bin");
    if (fs::exists(finals) && (!full_trajectories || fs::exists(raw))) {
        progress.advance(reps);
        return;
    }
    if (fs::exists(raw))
        throw std::runtime_error("Incomplete cache pair for " + raw.string());
    const auto raw_partial = raw.string() + ".partial";
    const auto finals_partial = finals.string() + ".partial";
    std::unique_ptr<Pickle> pickle;
    if (full_trajectories) pickle = std::make_unique<Pickle>(raw_partial, true);
    std::ofstream errors(finals_partial, std::ios::binary);
    errors.exceptions(std::ios::failbit | std::ios::badbit);

    std::seed_seq stream{seed, static_cast<std::uint32_t>(task.id),
                        static_cast<std::uint32_t>(method)};
    std::mt19937 rng(stream);
    std::uniform_int_distribution<std::size_t> pick(0, task.answers.size() - 1);
    std::bernoulli_distribution copy(task.copying);
    RunningMedian heaps(median ? users : 0);
    std::vector<double> results(users), votes(users), checkpoint_errors(checkpoints.size());
    const double own_weight = 1 - task.lambda;

    for (std::size_t k = 0; k < reps; ++k) {
        heaps.clear();
        double signal = 0;
        for (std::size_t t = 0; t < users; ++t) {
            double vote;
            if (t < 3 || (!historical && !corrected)) {
                vote = task.answers[pick(rng)];
            } else if ((historical || fixed_arrivals) && copy(rng)) {
                vote = signal;
            } else {
                const double anchor = task.lambda * signal;
                vote = anchor + own_weight * task.answers[pick(rng)];
                // Once we condition on a changed vote, c cancels.
                // Compare the rounded vote to the signal, as in sim_from_data.
                if (corrected && wait_for_non_copiers && vote == signal) {
                    const auto changed = [=](double answer) {
                        return anchor + own_weight * answer != signal;
                    };
                    if (std::none_of(task.answers.begin(), task.answers.end(), changed))
                        throw std::runtime_error("No corrected vote for task " + std::to_string(task.id));
                    do {
                        vote = anchor + own_weight * task.answers[pick(rng)];
                    } while (vote == signal);
                }
            }
            if (fixed_arrivals && t >= 3 && vote == signal) {
                results[t] = signal;
                votes[t] = std::numeric_limits<double>::quiet_NaN();
                continue;
            }
            signal = median ? heaps.add(vote)
                            : (t == 0 ? vote : (signal * static_cast<double>(t) + vote) / (t + 1));
            results[t] = signal;
            votes[t] = vote;
        }
        if (pickle) {
            pickle->begin_record();
            pickle->string("results"); pickle->array(results);
            pickle->string("votes"); pickle->array(votes);
            pickle->string("last_update"); pickle->integer(last_update(results, 0));
            pickle->end_record();
        }
        for (std::size_t i = 0; i < checkpoints.size(); ++i)
            checkpoint_errors[i] = (results[checkpoints[i] - 1] - task.truth) / task.sigma;
        errors.write(reinterpret_cast<const char*>(checkpoint_errors.data()),
                     checkpoint_errors.size() * sizeof(double));
        progress.advance();
    }
    if (pickle) pickle->finish();
    errors.close();
    if (fs::exists(finals)) fs::remove(finals);
    fs::rename(finals_partial, finals);
    if (pickle) fs::rename(raw_partial, raw);
}

int run(int argc, char** argv) {
    try {
        if (argc < 8)
            throw std::runtime_error("Usage: bias_variance_simulations TASKS OUT USERS REPS THREADS SEED [--fixed-arrivals] [--corrected-only] [--full-trajectories] CHECKPOINT...");
        const auto tasks = read_tasks(argv[1]);
        const fs::path out = argv[2];
        const auto users = std::stoull(argv[3]);
        const auto reps = std::stoull(argv[4]);
        const auto threads = std::stoull(argv[5]);
        const auto seed = std::stoul(argv[6]);
        std::vector<std::size_t> checkpoints;
        bool wait_for_non_copiers = true;
        bool corrected_only = false;
        bool full_trajectories = false;
        for (int i = 7; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--fixed-arrivals") wait_for_non_copiers = false;
            else if (arg == "--full-trajectories") full_trajectories = true;
            else if (arg == "--corrected-only") corrected_only = true;
            else checkpoints.push_back(std::stoull(arg));
        }
        if (seed > UINT32_MAX || users < 3 || users > INT32_MAX || reps < 2 || !threads || threads > 128 ||
            !std::is_sorted(checkpoints.begin(), checkpoints.end()) ||
            checkpoints.empty() || !checkpoints.front() || checkpoints.back() != users)
            throw std::runtime_error("Invalid simulation dimensions");

        const auto methods_per_task = corrected_only ? 1 : methods.size();
        const auto jobs = tasks.size() * methods_per_task;
        std::atomic<std::size_t> next{0};
        ProgressBar progress("Empirical runs", jobs * reps);
        std::mutex status;
        std::exception_ptr error;
        std::vector<std::thread> workers;
        workers.reserve(threads);
        for (std::size_t worker = 0; worker < threads; ++worker) {
            workers.emplace_back([&] {
                try {
                    for (auto job = next.fetch_add(1); job < jobs; job = next.fetch_add(1)) {
                        const auto method = corrected_only ? methods.size() - 1 : job % methods_per_task;
                        simulate(tasks[job / methods_per_task], method, users, reps,
                                 checkpoints, out, seed, wait_for_non_copiers, full_trajectories, progress);
                    }
                } catch (...) {
                    next.store(jobs);
                    std::lock_guard<std::mutex> lock(status);
                    if (!error) error = std::current_exception();
                }
            });
        }
        for (auto& worker : workers) worker.join();
        if (error) std::rethrow_exception(error);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}


}

namespace trajectories {
int run(int argc, char** argv) {
    if (argc != 5) throw std::runtime_error(
        "Usage: simulations trajectories USERS REPS SEED OUTPUT");
    const auto users = convergence::parse_uint(argv[1]);
    const auto reps = convergence::parse_uint(argv[2]);
    const auto seed = convergence::parse_uint(argv[3]);
    if (users < 3 || !reps || users > INT32_MAX)
        throw std::runtime_error("Require 3 <= USERS <= INT32_MAX and REPS > 0");
    const fs::path out = argv[4];
    if (fs::exists(out)) throw std::runtime_error("Output already exists");
    if (out.has_parent_path()) fs::create_directories(out.parent_path());
    const auto partial = out.string() + ".partial";
    Pickle pickle(partial);
    std::mt19937_64 rng(seed);
    std::gamma_distribution<double> beta_a(2), beta_b(3);
    std::bernoulli_distribution copy(0.3);
    std::vector<double> results(users);
    RunningMedian heaps(users);
    ProgressBar progress("Trajectory runs", 4 * reps);
    for (bool median : {false, true}) {
        for (bool social : {false, true}) {
            for (std::size_t k = 0; k < reps; ++k) {
                heaps.clear();
                double signal = 0;
                for (std::size_t t = 0; t < users; ++t) {
                    double vote = signal;
                    if (t < 3 || !social || !copy(rng)) {
                        const double a = beta_a(rng);
                        vote = a / (a + beta_b(rng));
                    }
                    signal = median ? heaps.add(vote)
                                    : (t == 0 ? vote : (signal * t + vote) / (t + 1));
                    results[t] = signal;
                }
                pickle.begin_record();
                pickle.string("statistic"); pickle.string(median ? "median" : "mean");
                pickle.string("condition"); pickle.string(social ? "c" : "no_c");
                pickle.string("results"); pickle.array(results);
                pickle.end_record();
                progress.advance();
            }
        }
    }
    pickle.finish();
    fs::rename(partial, out);
    return 0;
}
}

namespace experimental_convergence {
int run(int argc, char** argv) {
    if (argc != 6) throw std::runtime_error(
        "Usage: simulations experimental-convergence INPUT OUTPUT USERS REPS SEED");
    const fs::path out = argv[2];
    const auto users = convergence::parse_uint(argv[3]);
    const auto reps = convergence::parse_uint(argv[4]);
    const auto seed = convergence::parse_uint(argv[5]);
    if (users < 3 || !reps || users > INT32_MAX || seed > UINT32_MAX)
        throw std::runtime_error("Invalid simulation dimensions or seed");
    if (fs::exists(out)) throw std::runtime_error("Output already exists");
    std::ifstream input(argv[1]);
    if (!input) throw std::runtime_error("Cannot open task inputs");
    if (out.has_parent_path()) fs::create_directories(out.parent_path());
    const auto partial = out.string() + ".partial";
    std::ofstream output(partial);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output << "task_id,copying,lambda,convergence,terminal\n" << std::setprecision(17);
    RunningMedian heaps(users);
    std::vector<double> results(users);
    int task;
    double copying, lambda;
    std::size_t n;
    std::string copying_type, lambda_type;
    std::size_t settings = 0;
    for (std::string line; std::getline(input, line);)
        if (line.find_first_not_of(" \t\r\f\v") != std::string::npos) ++settings;
    input.clear();
    input.seekg(0);
    ProgressBar progress("Experimental convergence runs", settings * reps);
    std::mt19937 rng(static_cast<std::uint32_t>(seed));
    while (input >> task >> copying_type >> lambda_type >> copying >> lambda
                 >> n) {
        if (!n || !(copying >= 0 && copying <= 1) || !(lambda >= 0 && lambda <= 1))
            throw std::runtime_error("Invalid experimental convergence inputs");
        std::vector<double> answers(n);
        for (auto& answer : answers)
            if (!(input >> answer) || !std::isfinite(answer))
                throw std::runtime_error("Invalid control answer");
        std::uniform_int_distribution<std::size_t> pick(0, n - 1);
        std::bernoulli_distribution copy(copying);
        double total = 0, terminal = 0;
        for (std::size_t r = 0; r < reps; ++r) {
            heaps.clear();
            double signal = 0;
            for (std::size_t i = 0; i < users; ++i) {
                const double private_answer = answers[pick(rng)];
                const double vote = i < 3 ? private_answer
                    : (copy(rng) ? signal : lambda * signal + (1 - lambda) * private_answer);
                signal = heaps.add(vote);
                results[i] = signal;
            }
            total += last_update(results, 0);
            terminal += signal;
            progress.advance();
        }
        output << task << ',' << copying_type << ',' << lambda_type << ','
               << total / reps << ',' << terminal / reps << '\n';
    }
    if (!input.eof()) throw std::runtime_error("Invalid experimental convergence inputs");
    output.close();
    fs::rename(partial, out);
    return 0;
}
}

int main(int argc, char** argv) {
    if (argc < 2 || std::string(argv[1]) == "--help") {
        std::cout << "Usage: simulations MODE [OPTIONS]\n"
                  << "Modes: trajectories, convergence, experimental-convergence, empirical\n";
        return argc < 2 ? 1 : 0;
    }
    const std::string mode = argv[1];
    try {
        if (mode == "trajectories") return trajectories::run(argc - 1, argv + 1);
        if (mode == "convergence") return convergence::run(argc - 1, argv + 1);
        if (mode == "experimental-convergence") return experimental_convergence::run(argc - 1, argv + 1);
        if (mode == "empirical") return empirical::run(argc - 1, argv + 1);
        throw std::runtime_error("Unknown mode " + mode);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}

