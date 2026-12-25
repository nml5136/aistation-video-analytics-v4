#include "ais/service.hpp"
#include "station.grpc.pb.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <grpcpp/grpcpp.h>
#include <iostream>
#include <mutex>
#include <sys/stat.h>
#include <thread>

namespace ais {
namespace {
using grpc::StatusCode;
using Service = rpc::Node::Service;
using Context = grpc::ServerContext;
using Status = grpc::Status;
using namespace std::chrono_literals;

Scope scope(const rpc::GraphKey& key) {
    require(identifier(key.tenant()) && identifier(key.graph()), "invalid graph key");
    return {key.tenant(), key.graph(), key.test()};
}
struct Slot {
    std::shared_ptr<const Plan> plan;
    std::unique_ptr<Pipeline> pipeline;
    std::string digest;
    Millis until{};
    std::string override_state;
    std::string saved_detail;
    Json snapshot = Json::object();
    void retire(std::string state = {}) {
        if (pipeline) {
            pipeline->stop();
            saved_detail = pipeline->detail();
            snapshot = pipeline->metrics();
            const auto actual = pipeline->state();
            override_state = state.empty() || actual == "FAILED" ? actual : state;
            pipeline.reset();
        } else if (!state.empty())
            override_state = state;
    }
    bool running() const { return pipeline && !pipeline->done() && override_state.empty(); }
    void reply(rpc::Status* out) const {
        auto* k = out->mutable_key();
        k->set_tenant(plan->scope.tenant);
        k->set_graph(plan->scope.graph);
        k->set_test(plan->scope.test);
        out->set_revision(plan->revision);
        out->set_sha256(digest);
        out->set_lease_until_ms(until);
        out->set_state(override_state.empty() ? pipeline->state() : override_state);
        out->set_detail(pipeline ? pipeline->detail() : saved_detail);
        out->set_metrics(pipeline ? pipeline->metrics().dump() : snapshot.dump());
    }
};
bool lease_ok(Millis until) {
    auto t = now_ms();
    return until > t + 1000 && until <= t + 300000;
}
template <class Fn> Status guarded(Fn fn) {
    try {
        return fn();
    } catch (const Json::exception&) {
        return {StatusCode::INVALID_ARGUMENT, "invalid plan schema"};
    } catch (const std::invalid_argument& e) {
        return {StatusCode::INVALID_ARGUMENT, e.what()};
    } catch (const fs::filesystem_error&) {
        return {StatusCode::FAILED_PRECONDITION, "source or artifact is unavailable"};
    } catch (const std::exception& e) {
        std::fprintf(stderr, "node error: %s\n", e.what());
        return {StatusCode::INTERNAL, "worker operation failed"};
    }
}

class NodeService final : public Service {
    Runtime rt;
    Store& store;
    std::mutex lock;
    std::map<Scope, Slot> slots;
    std::unique_ptr<Pipeline> start(std::shared_ptr<const Plan> plan) {
        auto node = std::make_unique<Pipeline>(rt, plan, store);
        node->start();
        // Verify the actual NVMM path before accepting ownership. Offline RTSP
        // sources can still be recovered by nvurisrcbin after startup.
        auto deadline = std::chrono::steady_clock::now() + (plan->live ? 2500ms : 12000ms);
        while (!node->done() && std::chrono::steady_clock::now() < deadline) {
            if (node->metrics().at("analysis").value("frames", 0) > 0)
                break;
            std::this_thread::sleep_for(25ms);
        }
        if (node->state() == "FAILED" ||
            (!plan->live && !node->metrics().at("analysis").value("frames", 0)))
            throw std::runtime_error("graph startup failed");
        return node;
    }

    std::shared_ptr<const Plan> candidate(const rpc::Deployment& req) {
        require(req.plan().size() <= 2 * 1024 * 1024 && sha256(req.plan()) == req.sha256(),
                "deployment SHA mismatch");
        auto plan = std::make_shared<Plan>(Plan::parse(Json::parse(req.plan()), rt.home));
        require(plan->scope == scope(req.key()) && plan->revision == req.revision(),
                "deployment identity mismatch");
        check_device(*plan);
        return plan;
    }
    // Preview and admission deliberately share one native decision. The latter
    // is re-evaluated under the slot lock, even when a prior preview succeeded.
    Status impact(const rpc::Deployment& req, const Plan& next, const Slot* old, rpc::Impact& out) {
        auto current = old ? old->plan->revision : 0;
        if (current != req.expected() || req.revision() <= current)
            return {StatusCode::ABORTED, "stale expected revision"};
        const auto& key = next.scope;
        for (const auto& [id, other] : slots)
            if (id != key && other.running() && id.tenant == key.tenant && id.test == key.test)
                for (auto& a : other.plan->sources)
                    for (auto& b : next.sources)
                        if (a.ref == b.ref || a.uri == b.uri)
                            return {StatusCode::FAILED_PRECONDITION,
                                    "duplicate source: add bindings to the owning graph"};
        bool running = old && old->running();
        bool same = running && old->plan->can_update(next);
        if (req.require_in_place() && !same)
            return {StatusCode::FAILED_PRECONDITION,
                    "in-place deployment requires a compatible running graph"};
        out.set_in_place(same);
        out.set_action(!running                                         ? "START"
                       : !same                                          ? "REBUILD"
                       : old->plan->geometry_hash == next.geometry_hash ? "POLICY"
                                                                        : "SOURCES");
        for (const auto& s : next.sources) {
            if (same && old->plan->source_hashes.contains(s.id))
                out.add_retained_sources(s.id);
            else
                out.add_starting_sources(s.id);
        }
        if (running)
            for (const auto& s : old->plan->sources)
                if (!same || !next.source_hashes.contains(s.id))
                    out.add_stopping_sources(s.id);
        std::map<std::string, std::string> retained;
        if (same)
            for (const auto& b : old->plan->bindings)
                retained[b.id] = b.fingerprint;
        for (const auto& b : next.bindings) {
            if (retained.contains(b.id) && retained.at(b.id) == b.fingerprint)
                out.add_preserved_bindings(b.id);
            else
                out.add_initialized_bindings(b.id);
        }
        return Status::OK;
    }

  public:
    NodeService(const Runtime& runtime, Store& outbox) : rt(runtime), store(outbox) {}
    Status Capabilities(Context*, const rpc::Empty*, rpc::CapabilitiesReply* reply) override {
        return guarded([&] {
            reply->set_version("4.2.0");
            reply->set_sdk("DeepStream 9.2 / TensorRT 10.16");
            reply->set_instance(rt.instance);
            for (auto& name : plugins())
                reply->add_plugins(name);
            for (auto& device : devices())
                reply->add_gpu(device);
            for (auto& op : operators())
                reply->add_operators(op);
            return Status::OK;
        });
    }
    Status Preview(Context*, const rpc::Deployment* req, rpc::Impact* reply) override {
        return guarded([&] {
            auto plan = candidate(*req);
            std::lock_guard guard(lock);
            auto it = slots.find(plan->scope);
            return impact(*req, *plan, it == slots.end() ? nullptr : &it->second, *reply);
        });
    }
    Status Reconcile(Context*, const rpc::Deployment* req, rpc::Status* reply) override {
        return guarded([&]() -> Status {
            require(lease_ok(req->lease_until_ms()), "invalid lease deadline");
            auto plan = candidate(*req);
            auto key = plan->scope;
            std::lock_guard guard(lock);
            auto it = slots.find(key);
            Slot* old = it == slots.end() ? nullptr : &it->second;
            if (old && old->plan->revision == req->revision()) {
                if (old->digest != req->sha256())
                    return {StatusCode::ALREADY_EXISTS, "revision conflict"};
                if (old->running())
                    old->until = std::max(old->until, req->lease_until_ms());
                old->reply(reply);
                return Status::OK;
            }
            require(lease_ok(req->lease_until_ms()), "expired lease");
            rpc::Impact decision;
            auto admission = impact(*req, *plan, old, decision);
            if (!admission.ok())
                return admission;
            if (decision.in_place()) {
                try {
                    old->pipeline->update(plan);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "graph update failed: %s\n", e.what());
                    return {StatusCode::FAILED_PRECONDITION,
                            "source update not committed, inspect active revision"};
                }
                old->plan = plan;
                old->digest = req->sha256();
                old->until = req->lease_until_ms();
                old->reply(reply);
                return Status::OK;
            }
            bool restore = old && old->running();
            if (old) {
                old->retire("STOPPED");
            }
            std::unique_ptr<Pipeline> node;
            try {
                node = start(plan);
            } catch (const std::exception&) {
                if (restore && old->until > now_ms()) {
                    try {
                        old->pipeline = start(old->plan);
                        old->override_state.clear();
                    } catch (...) {
                        old->override_state = "ROLLBACK_FAILED";
                    }
                }
                return {StatusCode::FAILED_PRECONDITION,
                        "candidate graph could not start, inspect previous revision"};
            }
            auto& entry = slots[key];
            entry =
                Slot{plan, std::move(node), req->sha256(), req->lease_until_ms(), {}, {}, Json::object()};
            entry.reply(reply);
            return Status::OK;
        });
    }
    Status Inspect(Context*, const rpc::GraphKey* req, rpc::Status* reply) override {
        return guarded([&]() -> Status {
            std::lock_guard guard(lock);
            auto it = slots.find(scope(*req));
            if (it == slots.end())
                return {StatusCode::NOT_FOUND, "graph not found"};
            it->second.reply(reply);
            return Status::OK;
        });
    }
    Status Catalog(Context*, const rpc::Empty*, rpc::Fleet* reply) override {
        return guarded([&] {
            std::lock_guard guard(lock);
            for (auto& [_, s] : slots)
                s.reply(reply->add_graphs());
            return Status::OK;
        });
    }
    Status Renew(Context*, const rpc::Lease* req, rpc::Status* reply) override {
        return guarded([&]() -> Status {
            std::lock_guard guard(lock);
            auto it = slots.find(scope(req->key()));
            if (it == slots.end())
                return {StatusCode::NOT_FOUND, "graph not found"};
            auto& s = it->second;
            if (s.plan->revision != req->revision())
                return {StatusCode::ABORTED, "revision conflict"};
            require(lease_ok(req->until_ms()), "invalid lease");
            if (s.running() && s.until > now_ms())
                s.until = std::max(s.until, req->until_ms());
            s.reply(reply);
            return Status::OK;
        });
    }
    Status Stop(Context*, const rpc::StopRequest* req, rpc::Status* reply) override {
        return guarded([&]() -> Status {
            std::lock_guard guard(lock);
            auto it = slots.find(scope(req->key()));
            if (it == slots.end())
                return {StatusCode::NOT_FOUND, "graph not found"};
            auto& s = it->second;
            if (s.plan->revision != req->revision())
                return {StatusCode::ABORTED, "stale stop"};
            s.retire("STOPPED");
            s.until = 0;
            s.reply(reply);
            return Status::OK;
        });
    }
    // Every graph owns a running bus thread. Signal all of them before
    // joining any one to keep the Smart Record grace period independent
    // of the number of graphs. No more RPCs are accepted at this point.
    bool drain() {
        std::lock_guard guard(lock);
        for (auto& [_, s] : slots)
            if (s.pipeline)
                s.pipeline->request_stop();
        bool ok = true;
        for (auto& [_, s] : slots)
            if (s.pipeline) {
                s.retire();
                ok &= s.override_state != "FAILED";
            }
        return ok;
    }
    void expire() {
        std::lock_guard guard(lock);
        for (auto& [_, s] : slots) {
            if (s.pipeline && s.pipeline->done())
                s.retire();
            else if (s.running() && s.until <= now_ms())
                s.retire("EXPIRED");
        }
    }
};
} // namespace

int serve(const Runtime& rt, Store& store) {
    auto path = rt.home / "run/node.sock";
    require(path.string().size() < 104, "AIS_HOME path too long for a Unix socket");
    if (fs::exists(path)) {
        require(fs::is_socket(path), "node socket path already exists");
        fs::remove(path);
    }
    NodeService service(rt, store);
    grpc::ServerBuilder builder;
    builder.AddListeningPort("unix:" + path.string(), grpc::InsecureServerCredentials());
    builder.RegisterService(&service);
    auto server = builder.BuildAndStart();
    require(server && ::chmod(path.c_str(), 0600) == 0, "cannot bind private node socket");
    std::cout << "AIStation native node ready " << rt.instance << std::endl;
    while (!shutdown_requested) {
        service.expire();
        std::this_thread::sleep_for(200ms);
    }
    server->Shutdown(std::chrono::system_clock::now() + std::chrono::seconds(30));
    server->Wait();
    const bool drained = service.drain();
    std::error_code ec;
    fs::remove(path, ec);
    return drained ? 0 : 2;
}
} // namespace ais
