#include "ais/pipeline.hpp"
#include "ais/service.hpp"
#include <csignal>
#include <gst/gst.h>
#include <iostream>
#include <sys/file.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace ais {
volatile std::sig_atomic_t shutdown_requested = 0;
namespace {
void on_signal(int) {
    shutdown_requested = 1;
}
class Loop {
    GMainLoop* loop = g_main_loop_new(nullptr, FALSE);
    std::thread thread;

  public:
    Loop() : thread([this] { g_main_loop_run(loop); }) {}
    ~Loop() {
        g_main_context_invoke(
            nullptr,
            [](gpointer loop) {
                g_main_loop_quit(static_cast<GMainLoop*>(loop));
                return G_SOURCE_REMOVE;
            },
            loop);
        thread.join();
        g_main_loop_unref(loop);
    }
};
class Lock {
    int fd;

  public:
    explicit Lock(const fs::path& path) : fd(::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600)) {
        require(fd >= 0 && flock(fd, LOCK_EX | LOCK_NB) == 0, "another worker holds AIS_HOME");
    }
    ~Lock() {
        if (fd >= 0)
            ::close(fd);
    }
};
int run(int argc, char** argv) {
    ::umask(0077);
    ::setenv("USE_NEW_NVSTREAMMUX", "yes", 1);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::signal(SIGPIPE, SIG_IGN);
    gst_init(nullptr, nullptr);
    std::string cmd = argc >= 2 ? argv[1] : "probe";
    fs::path bin = fs::canonical("/proc/self/exe").parent_path();
    fs::path home = std::getenv("AIS_HOME") ? std::getenv("AIS_HOME") : "state";
    fs::path sdk = std::getenv("DS_ROOT") ? std::getenv("DS_ROOT") : DEFAULT_DS_ROOT;
    Runtime rt{fs::absolute(home), fs::canonical(sdk), bin, random_id()};
    auto release = read_file(rt.ds_root / "version", 2048);
    require(release.starts_with("Version: 9.2."), "DeepStream 9.2 required");
    if (cmd == "probe") {
        std::cout << Json{{"deepstream", release.substr(9, release.find('\n') - 9)},
                          {"plugins", plugins()},
                          {"gpu", devices()},
                          {"operators", operators()},
                          {"node", "4.2"}}
                         .dump()
                  << std::endl;
        return 0;
    }
    if (cmd == "warmup" && argc == 3) {
        std::string input;
        std::getline(std::cin, input);
        require(input.size() <= 2 * 1024 * 1024, "oversized admission plan");
        auto plan = Plan::parse(Json::parse(input), rt.home);
        check_device(plan);
        std::cout << warm_engine(plan, argv[2]).dump() << std::endl;
        return 0;
    }
    fs::create_directories(rt.home / "run");
    Lock lock(rt.home / "run/worker.lock");
    Store store(rt.home);
    Loop loop;
    if (cmd == "serve" && argc == 2)
        return serve(rt, store);
    if (cmd == "once" && argc == 3) {
        auto plan = std::make_shared<Plan>(Plan::parse(Json::parse(read_file(argv[2])), rt.home));
        require(plan->scope.test, "once is for the isolated test namespace");
        Pipeline graph(rt, plan, store);
        graph.start();
        while (!shutdown_requested && !graph.done())
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
        graph.stop();
        Json result = {{"state", graph.state()}, {"detail", graph.detail()}, {"metrics", graph.metrics()}};
        if (auto path = std::getenv("AIS_RESULT"))
            write_atomic(path, result.dump(2));
        std::cout << result.dump() << std::endl;
        return graph.state() == "EOS" ? 0 : 2;
    }
    throw std::invalid_argument("usage: ais-node probe | serve | once PLAN.json");
}
} // namespace
} // namespace ais
int main(int argc, char** argv) {
    try {
        return ais::run(argc, argv);
    } catch (const nlohmann::json::exception& e) {
        std::cerr << "invalid input schema (" << e.id << ")\n";
    } catch (const std::exception& e) {
        std::cerr << "ais-node: " << e.what() << "\n";
    }
    return 1;
}
