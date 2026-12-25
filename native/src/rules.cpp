#include "ais/extension.hpp"
#include "ais/instrument.hpp"
#include "ais/logic.hpp"
#include <algorithm>
#include <cmath>
#include <deque>

namespace ais {
namespace {
using logic::Truth;
using enum Truth;
struct Life {
    bool active{};
    int positive{}, negative{};
    Millis first{-1}, clear{-1}, last{-1}, notified{-1}, closed{-1};
    Json start, initial, first_clear;
    std::string incident;
    void gap() {
        positive = negative = 0;
        first = clear = -1;
        if (!active) {
            start = nullptr;
            initial = nullptr;
        }
        first_clear = nullptr;
    }
};
struct Clock {
    std::string session;
    Millis pts{-1};
    uint64_t seq{};
};
struct State {
    logic::Program program;
    std::map<std::string, Life> lives;
    Millis last{-1}, next{-1}, last_good{-1}, last_device_seen{-1};
    std::optional<double> previous;
    Millis fresh_utc{-1}, last_review{-1};
    std::string stale_incident;
    std::string device, candidate;
    int confirmations{};
    // Store alternating, already debounced edges. Compare equal-polarity
    // phases so slow/fast duty cycles are both valid.
    std::deque<std::pair<Millis, std::string>> edges;
    bool flashing{};
    void reset_edges() {
        edges.clear();
        flashing = false;
    }
    std::map<std::string, Millis> pulse;
    std::map<std::string, uint64_t> totals;
    std::map<std::string, std::deque<Millis>> windows;
    void gap() {
        program.gap();
        for (auto& [_, life] : lives)
            life.gap();
        previous.reset();
        candidate.clear();
        confirmations = 0;
        reset_edges();
    }
};
// Feed samples and composite conditions must use exactly the same identity,
// quality, range and rejection checks.
Json validated_sample(const Frame& f, const std::string& id, const Json& point, bool device) {
    auto it = f.readings.find(id);
    Json read = it == f.readings.end() ? invalid_reading(point, "NOT_OBSERVED") : it->second;
    if (!f.faults.empty())
        read = invalid_reading(point, "FRAME_QUALITY");
    if (read.value("point", "") != id ||
        read.value("calibration", "") != point.at("version").get<std::string>() ||
        read.value("unit", "") != point.at("unit").get<std::string>())
        read = invalid_reading(point, "IDENTITY");
    bool valid = read.value("valid", false) && read.value("quality", "GOOD") == "GOOD";
    if (valid) {
        if (device)
            valid = read.contains("state") && read.at("state").is_string() &&
                    identifier(read.at("state").get<std::string>());
        else
            valid = read.contains("value") && read.at("value").is_number() &&
                    std::isfinite(read.at("value").get<double>()) &&
                    read.at("value").get<double>() >= point.at("minimum").get<double>() &&
                    read.at("value").get<double>() <= point.at("maximum").get<double>();
        if (!valid)
            read = invalid_reading(point, "INVALID_RESULT");
    }
    if (!valid)
        read.erase("value");
    read["valid"] = valid;
    read["quality"] = valid ? "GOOD" : "INVALID";
    if (!valid)
        read.erase("state");
    return read;
}
bool fact_matches(const Json& data, const Json& policy, bool conflict) {
    if (data.is_array()) {
        for (auto& value : data)
            if (fact_matches(value, policy, conflict))
                return true;
    } else if (data.is_object()) {
        if (conflict && data.contains("conflict") && data.at("conflict") == true)
            return true;
        if (!conflict) {
            for (auto k : {"confidence", "score"})
                if (data.contains(k) && data.at(k).is_number() && data.at(k) >= policy.at("min_score") &&
                    data.at(k) <= policy.at("max_score"))
                    return true;
        }
        for (auto k :
             {"inputs", "conditions", "association", "attribute", "roi", "child", "facts", "extension"})
            if (data.contains(k) && fact_matches(data.at(k), policy, conflict))
                return true;
    }
    return false;
}
bool should_review(const Json& policy, const std::string& uuid, const std::string& kind,
                   const std::string& phase, const Json& facts) {
    for (auto& trigger : policy.at("triggers")) {
        if (trigger == "always" || (trigger == "change" && phase == "CHANGE") ||
            (trigger == "jump" && kind == "jump") || (trigger == "inspection" && facts.contains("prompt")))
            return true;
        if (trigger == "confidence" && fact_matches(facts, policy, false))
            return true;
        if (trigger == "conflict" && fact_matches(facts, policy, true))
            return true;
        if (trigger == "sample" && double(std::stoull(uuid.substr(0, 12), nullptr, 16)) / 281474976710656. <
                                       policy.at("sample_rate").get<double>())
            return true;
    }
    return false;
}

struct Output {
    const Plan& plan;
    const Binding& b;
    const Frame& f;
    Report& report;
    State& state;

    std::string id(const std::string& kind, const std::string& phase, const std::string& subject) const {
        return sha256(Json::array({plan.scope.str(), plan.revision, b.id, b.fingerprint, f.key(), kind,
                                   phase, subject})
                          .dump());
    }
    std::string send(std::string kind, std::string phase, std::string subject, Json body,
                     bool capture = true) {
        auto uuid = id(kind, phase, subject);
        body["binding_sha"] = b.fingerprint;
        bool review = capture && b.review && (phase == "OPEN" || phase == "PULSE" || phase == "CHANGE");
        if (review && !b.review_config.is_null()) {
            body["review_policy"] = b.review_config;
            review = should_review(b.review_config, uuid, kind, phase, body) &&
                     (state.last_review < 0 ||
                      f.pts - state.last_review >= b.review_config.at("cooldown_ms").get<Millis>());
            if (review)
                state.last_review = f.pts;
        }
        report.records.push_back({uuid, std::move(kind), b.id, b.code, std::move(phase), std::move(subject),
                                  std::move(body), capture && b.evidence, review, capture && b.record});
        return uuid;
    }
    void life(const std::string& subject, Truth value, Json facts, const std::string& kind = "alarm",
              Millis hold_override = -1, Millis clear_override = -1) {
        Millis now = f.pts;
        auto& l = state.lives[subject];
        if (l.last >= 0 && now - l.last > b.max_gap_ms)
            l.gap();
        l.last = now;
        if (value == Unknown) {
            l.gap();
            return;
        }
        if (value == Yes) {
            l.negative = 0;
            l.clear = -1;
            l.first_clear = nullptr;
            if (l.active) {
                if (b.repeat_ms && now - l.notified >= b.repeat_ms) {
                    facts["incident"] = l.incident;
                    facts["first_frame"] = l.start;
                    send(kind, "REMIND", subject, std::move(facts), false);
                    l.notified = now;
                }
                return;
            }
            if (l.closed >= 0 && now - l.closed < b.cooldown_ms)
                return;
            if (l.positive++ == 0) {
                l.first = now;
                l.start = f.stamp();
                l.initial = facts;
            }
            int hits = hold_override >= 0 ? 1 : b.hits;
            Millis hold = hold_override >= 0 ? hold_override : b.hold_ms;
            if (l.positive < hits || now - l.first < hold)
                return;
            l.active = true;
            l.notified = now;
            l.incident = id(kind, "OPEN", subject);
            facts["incident"] = l.incident;
            facts["first_frame"] = l.start;
            facts["first_facts"] = l.initial;
            facts["confirmed_frame"] = f.stamp();
            facts["hits"] = l.positive;
            if (kind == "limit")
                facts["first_breach_frame"] = l.start;
            send(kind, "OPEN", subject, std::move(facts));
            return;
        }
        l.positive = 0;
        l.first = -1;
        if (!l.active)
            return;
        if (l.negative++ == 0) {
            l.clear = now;
            l.first_clear = f.stamp();
        }
        Millis wait = clear_override >= 0 ? clear_override : b.recover_ms;
        if (l.negative < (clear_override >= 0 ? 1 : b.recover_hits) || now - l.clear < wait)
            return;
        facts["incident"] = l.incident;
        facts["first_frame"] = l.start;
        facts["clear_started"] = l.first_clear;
        facts["confirmed_frame"] = f.stamp();
        send(kind, "RECOVER", subject, std::move(facts), false);
        l.active = false;
        l.closed = now;
        l.gap();
    }
    void signal(const logic::Result& result) {
        if (!result.available) {
            state.gap();
            return;
        }
        if (b.mode == "counter" || b.mode == "pulse") {
            for (auto& [key, s] : result.signals)
                if (s.value == Yes) {
                    auto facts = s.facts;
                    std::string direction = facts.value("direction", "");
                    std::string target = key + "/" + direction;
                    if (state.pulse.contains(target) && f.pts - state.pulse.at(target) < b.cooldown_ms)
                        continue;
                    state.pulse[target] = f.pts;
                    if (b.mode == "counter") {
                        auto& window = state.windows[direction];
                        window.push_back(f.pts);
                        while (!window.empty() && f.pts - window.front() >= 2000)
                            window.pop_front();
                        facts["delta"] = 1;
                        facts["total"] = ++state.totals[direction];
                        facts["window_2s"] = window.size();
                        send("count", "INCREMENT", key, std::move(facts));
                    } else
                        send("event", "PULSE", key, std::move(facts));
                }
            std::erase_if(state.pulse,
                          [&](auto& p) { return f.pts - p.second > std::max(b.cooldown_ms, 1000); });
            return;
        }
        bool is_quality = plan.nodes[b.root].op == "quality";
        for (auto& [key, s] : result.signals) {
            if (key.starts_with("@"))
                continue;
            life(key, s.value, s.facts, is_quality ? "quality" : "alarm");
        }
        for (auto& [key, l] : state.lives) {
            if (result.signals.contains(key))
                continue;
            if (l.active || l.positive > 0) {
                // A different unhealthy reason is not a healthy recovery frame.
                auto missing = is_quality && !f.faults.empty() ? Unknown : No;
                life(key, missing, {{"reason", is_quality ? "HEALTHY" : "LEFT"}},
                     is_quality ? "quality" : "alarm");
            }
        }
        std::erase_if(state.lives, [&](auto& it) {
            auto& l = it.second;
            return !l.active && f.pts - l.last > std::max({10000, b.cooldown_ms, b.max_gap_ms});
        });
    }
    void blink(const Json& cfg, const std::string& point, const std::string& value) {
        auto& q = state.edges;
        const Millis min = cfg.at("min_phase_ms"), max = cfg.at("max_phase_ms");
        const auto want = size_t(cfg.at("cycles").get<int>() * 2 + 1);
        auto stop = [&](std::string reason) {
            if (state.flashing)
                send("indicator", "FLASH_END", point, {{"reason", reason}, {"state", value}});
            state.reset_edges();
        };
        if (!q.empty()) {
            auto [start, old] = q.back();
            if (value == old) {
                if (f.pts - start > max)
                    stop("STEADY");
                return;
            }
            Millis elapsed = state.last_device_seen - start;
            bool alternates = (old == "OFF") != (value == "OFF");
            if (!alternates || (value != "OFF" && q.size() >= 2 && value != q[q.size() - 2].second))
                stop("DIFFERENT_COLOR");
            else if (elapsed < min || elapsed > max)
                stop("PHASE_LENGTH");
            else if (q.size() >= 3) {
                Millis previous = q[q.size() - 2].first - q[q.size() - 3].first;
                if (std::abs(elapsed - previous) > cfg.at("jitter").get<double>() * previous)
                    stop("IRREGULAR");
            }
        }
        q.emplace_back(state.last_device_seen, value);
        if (q.size() > want)
            q.pop_front();
        if (!state.flashing && q.size() == want) {
            auto duration = q.back().first - q.front().first;
            state.flashing = true;
            send("indicator", "FLASH_START", point,
                 {{"color", value == "OFF" ? q[1].second : value},
                  {"cycles", want / 2},
                  {"period_ms", double(duration) / (want / 2)},
                  {"edges", q}});
        }
    }
    void sample() {
        auto id = plan.nodes[b.root].args.at("point").get<std::string>();
        auto& point = plan.points.at(id);
        bool device = plan.nodes[b.root].op == "device";
        auto read = validated_sample(f, id, point, device);
        bool valid = read.at("valid");
        auto reading = send(device ? "device" : "reading", valid ? "GOOD" : "INVALID", id, read, false);
        if (device) {
            if (!valid) {
                state.candidate.clear();
                state.confirmations = 0;
                if (state.flashing)
                    send("indicator", "INTERRUPTED", id, {{"reason", "INVALID_OBSERVATION"}}, false);
                state.reset_edges();
                return;
            }
            std::string next = read.at("state");
            if (next != state.candidate) {
                state.candidate = next;
                state.confirmations = 0;
                state.last_device_seen = f.pts;
            }
            if (++state.confirmations >= b.hits && f.pts - state.last_device_seen >= b.hold_ms) {
                auto& cfg = point.at("device");
                if (cfg.contains("blink") && !cfg.at("blink").is_null())
                    blink(cfg.at("blink"), id, next);
                if (state.device != next && !state.device.empty() && !state.flashing)
                    send("indicator", "CHANGE", id,
                         {{"previous", state.device}, {"state", next}, {"reading_id", reading}});
                state.device = next;
            }
            return;
        }
        if (b.limits.is_null())
            return;
        if (valid) {
            if (!state.stale_incident.empty()) {
                send("stale", "RECOVER", id,
                     {{"incident", state.stale_incident},
                      {"reason", "FRESH_SAMPLE"},
                      {"reading_id", reading}},
                     false);
                state.stale_incident.clear();
            }
            state.fresh_utc = f.utc;
        } else if (state.fresh_utc < 0)
            state.fresh_utc = f.utc;
        auto& cfg = b.limits;
        Json facts = {{"point", id},
                      {"reading_id", reading},
                      {"unit", point.at("unit")},
                      {"calibration", point.at("version")}};
        life(id + "/unreadable", logic::truth(!valid), facts, "quality",
             cfg.at("unreadable_ms").get<Millis>(), 0);
        if (!valid) {
            for (auto name : {"high", "low"})
                if (!cfg.at(name).is_null())
                    life(id + "/" + name, Unknown, facts, "limit");
            state.previous.reset();
            return;
        }
        if (state.last_good >= 0 && f.pts - state.last_good > cfg.at("stale_ms").get<Millis>()) {
            for (auto name : {"high", "low"})
                state.lives[id + "/" + name].gap();
            state.previous.reset();
        }
        double value = read.at("value");
        facts["value"] = value;
        if (!cfg.at("jump").is_null() && state.previous &&
            std::abs(*state.previous - value) > cfg.at("jump").get<double>()) {
            auto payload = facts;
            payload["previous"] = *state.previous;
            send("jump", "PULSE", id, payload);
        }
        for (auto name : {"high", "low"}) {
            if (cfg.at(name).is_null())
                continue;
            std::string key = id + "/" + name;
            double threshold = cfg.at(name), h = cfg.at("hysteresis");
            bool high = std::string_view(name) == "high";
            bool trigger = high ? value >= threshold : value <= threshold;
            bool release = high ? value <= threshold - h : value >= threshold + h;
            auto& l = state.lives[key];
            auto payload = facts;
            payload["side"] = name;
            payload["threshold"] = threshold;
            auto condition = l.active ? (!release || trigger) : trigger;
            life(key, logic::truth(condition), std::move(payload), "limit");
        }
        state.last_good = f.pts;
        state.previous = value;
    }
};
} // namespace

struct Rules::Impl {
    std::shared_ptr<const Plan> plan;
    std::map<std::string, Clock> seen;
    std::map<std::string, logic::Observations> observations;
    std::map<std::string, State> states;
    std::map<std::string, bool> offline;
    std::map<std::string, std::string> down_ids;
    uint64_t evaluated{}, late{}, gaps{}, invalid{}, records{}, preserved{};
    explicit Impl(std::shared_ptr<const Plan> p) : plan(std::move(p)) {}
    Report process(const Frame& f) {
        plan->source(f.source);
        Report out;
        out.scope = plan->scope;
        out.revision = plan->revision;
        out.frame = f.stamp();
        auto& clock = seen[f.source];
        bool reset = clock.session != f.session || f.discontinuity;
        if (!reset && clock.pts >= 0 && (f.pts <= clock.pts || f.seq <= clock.seq)) {
            ++late;
            return out;
        }
        clock = {f.session, f.pts, f.seq};
        auto& feed = observations[f.source];
        if (reset || !f.faults.empty())
            feed.clear();
        // Snapshot once before walking bindings. Changing their order cannot
        // move the same-frame observations into a different time window.
        for (const auto& [id, point] : plan->points) {
            if (point.at("source") != f.source)
                continue;
            if (auto producer = plan->producers.find(id); producer != plan->producers.end()) {
                auto& b = *std::find_if(plan->bindings.begin(), plan->bindings.end(),
                                        [&](auto& v) { return v.id == producer->second; });
                if (!logic::on_shift(b.schedule, f.utc)) {
                    feed.erase(id);
                    continue;
                }
                if (f.scheduled ? !f.due.contains(b.id) : !reset && states[b.id].next > f.pts)
                    continue;
            } else if (!f.readings.contains(id)) {
                continue;
            }
            const bool device = !point.at("device").is_null() ||
                                (point.contains("output") && point.at("output") == "state");
            auto& current = feed[id];
            auto reading = validated_sample(f, id, point, device);
            current.previous_value.reset();
            current.previous_pts = current.pts;
            // Derivatives belong to consecutive acquisition samples, never to a
            // slower consumer that could skip an intervening rejection.
            if (!device && current.pts >= 0 && current.reading.at("valid").get<bool>() &&
                reading.at("valid").get<bool>())
                current.previous_value = current.reading.at("value").get<double>();
            current.pts = f.pts;
            current.reading = std::move(reading);
        }
        for (const auto& b : plan->bindings) {
            if (b.source != f.source || b.mode == "health")
                continue;
            auto& state = states[b.id];
            if (reset) {
                state.gap();
                // Tracker and spatial cluster IDs are only valid in one source session.
                // Closing a lost identity is not evidence of a safe recovery.
                if (b.mode == "alarm" && plan->nodes[b.root].op != "quality") {
                    Output end{*plan, b, f, out, state};
                    for (const auto& [subject, life] : state.lives)
                        if (life.active && subject != "scene")
                            end.send("alarm", "INTERRUPTED", subject,
                                     {{"reason", "SOURCE_EPOCH"},
                                      {"incident", life.incident},
                                      {"first_frame", life.start}},
                                     false);
                    std::erase_if(state.lives, [](auto& entry) { return entry.first != "scene"; });
                }
                state.last_review = state.last = state.next = state.last_good = -1;
                state.pulse.clear();
                state.windows.clear();
                for (auto& [_, l] : state.lives) {
                    l.closed = -1;
                    l.last = -1;
                    l.notified = f.pts;
                }
            }
            if (f.scheduled) {
                if (!f.due.contains(b.id))
                    continue;
            } else {
                if (state.next < 0)
                    state.next = f.pts;
                if (f.pts < state.next)
                    continue;
                state.next += ((f.pts - state.next) / b.period_ms + 1) * b.period_ms;
            }
            if (state.last >= 0 && f.pts - state.last > b.max_gap_ms) {
                state.gap();
                ++gaps;
            }
            state.last = f.pts;
            if (!logic::on_shift(b.schedule, f.utc)) {
                state.gap();
                continue;
            }
            ++evaluated;
            Output handle{*plan, b, f, out, state};
            auto& root = plan->nodes[b.root];
            if (b.mode == "sample") {
                handle.sample();
                continue;
            }
            if (!f.faults.empty() && root.op != "quality") {
                state.gap();
                ++invalid;
                continue;
            }
            auto result = state.program.evaluate(*plan, b, f, feed);
            if (!result.available)
                ++invalid;
            handle.signal(result);
        }
        records += out.records.size();
        return out;
    }
};
Rules::Rules(std::shared_ptr<const Plan> plan) : p(std::make_unique<Impl>(std::move(plan))) {}
Rules::~Rules() = default;
Rules::Rules(Rules&&) noexcept = default;
Rules& Rules::operator=(Rules&&) noexcept = default;
Report Rules::process(const Frame& f) {
    return p->process(f);
}
Report Rules::health(const std::string& source, const std::string& session, Millis utc, bool up) {
    p->plan->source(source);
    Frame f;
    f.source = source;
    f.session = session;
    f.utc = f.pts = utc;
    f.live = true;
    f.seq = uint64_t(utc);
    if (!up)
        f.faults.insert("offline");
    Report r;
    r.frame = f.stamp();
    r.scope = p->plan->scope;
    r.revision = p->plan->revision;
    bool changed = p->offline[source] != !up;
    p->offline[source] = !up;
    if (changed)
        p->observations.erase(source);
    r.frame["clock"] = "wall";
    for (auto& b : p->plan->bindings)
        if (b.source == source) {
            auto& st = p->states[b.id];
            if (changed)
                st.gap();
            Output output{*p->plan, b, f, r, st};
            if (b.mode == "sample" && !b.limits.is_null()) {
                if (!logic::on_shift(b.schedule, utc)) {
                    st.fresh_utc = utc;
                    continue;
                }
                if (st.fresh_utc < 0)
                    st.fresh_utc = utc;
                if (st.stale_incident.empty() &&
                    utc - st.fresh_utc >= b.limits.at("stale_ms").get<Millis>()) {
                    auto point = p->plan->nodes[b.root].args.at("point").get<std::string>();
                    st.stale_incident = output.id("stale", "OPEN", point);
                    output.send("stale", "OPEN", point,
                                {{"incident", st.stale_incident},
                                 {"reason", "NO_FRESH_READING"},
                                 {"duration_ms", utc - st.fresh_utc}},
                                false);
                }
            }
            if (!changed || b.mode != "health")
                continue;
            auto kind = "stream";
            auto subject = source;
            auto& incident = p->down_ids[b.id];
            if (!up)
                incident = output.id(kind, "OPEN", subject);
            if (!incident.empty())
                output.send(kind, up ? "RECOVER" : "OPEN", subject,
                            {{"incident", incident}, {"reason", up ? "STREAM_BACK" : "STREAM_DOWN"}},
                            false);
            if (up)
                incident.clear();
        }
    p->records += r.records.size();
    return r;
}
void Rules::update(std::shared_ptr<const Plan> next) {
    require(next->scope == p->plan->scope && next->revision > p->plan->revision, "invalid update");
    std::map<std::string, std::string> old;
    for (auto& b : p->plan->bindings)
        old.emplace(b.id, b.fingerprint);
    std::set<std::string> keep;
    for (auto& b : next->bindings)
        if (old.contains(b.id) && old.at(b.id) == b.fingerprint)
            keep.insert(b.id);
    std::erase_if(p->states, [&](auto& item) { return !keep.contains(item.first); });
    std::erase_if(p->down_ids, [&](auto& item) { return !keep.contains(item.first); });
    // Compiling an unrelated branch may shift the topological indexes.
    // Re-key memories by stable operator ID before switching the plan.
    std::map<std::string, size_t> relocated;
    for (size_t i = 0; i < next->nodes.size(); ++i)
        relocated[next->nodes[i].id] = i;
    for (auto& [_, state] : p->states) {
        std::map<size_t, logic::Memory> moved;
        for (auto& [i, memory] : state.program.nodes)
            moved.emplace(relocated.at(p->plan->nodes.at(i).id), std::move(memory));
        state.program.nodes = std::move(moved);
    }
    auto removed = [&](const auto& item) { return !next->source_hashes.contains(item.first); };
    std::erase_if(p->seen, removed);
    std::erase_if(p->offline, removed);
    for (auto& [src, feed] : p->observations) {
        std::erase_if(feed, [&](const auto& pair) {
            const auto& key = pair.first;
            return !next->points.contains(key) || p->plan->points.at(key) != next->points.at(key) ||
                   !next->producers.contains(key) || !keep.contains(next->producers.at(key));
        });
    }
    std::erase_if(p->observations, removed);
    p->preserved = p->states.size();
    p->plan = std::move(next);
}
Json Rules::metrics() const {
    size_t active = 0;
    for (auto& [_, state] : p->states)
        for (auto& [__, l] : state.lives)
            if (l.active)
                ++active;
    Json plugins = Json::object();
    for (const auto& [key, plugin] : p->plan->extensions)
        plugins[key] = plugin->metrics();
    return {{"extensions", plugins},
            {"evaluated", p->evaluated},
            {"records", p->records},
            {"late", p->late},
            {"gaps", p->gaps},
            {"unavailable", p->invalid},
            {"revision", p->plan->revision},
            {"preserved", p->preserved},
            {"active", active}};
}
} // namespace ais
