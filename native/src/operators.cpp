#include "ais/extension.hpp"
#include "ais/logic.hpp"
#include <algorithm>
#include <cmath>
#include <ctime>
#include <numbers>

namespace ais::logic {
using enum Truth;
bool on_shift(const Json& windows, Millis utc) {
    if (windows.empty())
        return true;
    for (auto& w : windows) {
        time_t t = utc / 1000 + w.at("offset_minutes").get<int>() * 60;
        std::tm tm{};
        gmtime_r(&t, &tm);
        int minute = tm.tm_hour * 60 + tm.tm_min;
        int weekday = tm.tm_wday ? tm.tm_wday : 7;
        int start = w.at("start"), end = w.at("end");
        if (start < end) {
            if (minute < start || minute >= end)
                continue;
        } else {
            if (minute >= end && minute < start)
                continue;
            if (minute < end)
                weekday = weekday == 1 ? 7 : weekday - 1;
        }
        for (auto& d : w.at("weekdays"))
            if (d == weekday)
                return true;
    }
    return false;
}
namespace {
double diff_deg(double a, double b) {
    return std::abs(std::remainder(a - b, 360.));
}
Result missing() {
    return {false, {}};
}
Result scene(Truth t, Json facts = Json::object()) {
    Result r;
    r.signals["scene"] = {t, nullptr, std::move(facts)};
    return r;
}
Result select(const Json& a, const Frame& f) {
    auto model = a.at("model").get<std::string>();
    if (!f.evaluated.contains(model))
        return missing();
    Result out;
    size_t n = 0;
    const auto& labels = a.at("labels");
    for (const auto& o : f.objects) {
        if (o.model != model || (o.observed && o.score < a.at("score").get<double>()) ||
            o.box.h < a.at("min_height").get<double>() ||
            std::find(labels.begin(), labels.end(), o.label) == labels.end())
            continue;
        auto key = o.track.empty() ? "@" + std::to_string(++n) : o.track;
        out.signals[key] = {o.observed ? Yes : Unknown,
                            &o,
                            {{"track", o.track}, {"box", o.box}, {"label", o.label}, {"score", o.score}}};
    }
    return out;
}
Result inside(Result in, const Json& args) {
    auto zone = args.at("zone").get<Polygon>();
    auto except = args.at("exclude").get<std::vector<Polygon>>();
    for (auto& [key, s] : in.signals) {
        if (s.value == No || !s.object)
            continue;
        auto b = s.object->box;
        Point anchor = args.at("anchor") == "foot" ? b.foot() : b.center();
        if (!contains(zone, anchor) ||
            std::any_of(except.begin(), except.end(), [&](auto& z) { return contains(z, anchor); }))
            s.value = No;
        s.facts["anchor"] = anchor;
    }
    return in;
}
Result count(const Result& in, const Json& a) {
    if (!in.available)
        return missing();
    std::vector<std::string> actors;
    int uncertain = 0;
    for (auto& [k, s] : in.signals) {
        if (s.value == Yes)
            actors.push_back(k);
        if (s.value == Unknown)
            ++uncertain;
    }
    int min = a.at("at_least"), max = a.at("at_most"), n = int(actors.size());
    Truth value = n > max || n + uncertain < min ? No : (n >= min && n + uncertain <= max ? Yes : Unknown);
    return scene(value, {{"count", n}, {"tracks", actors}, {"uncertain", uncertain}});
}
Result join(const Node& op, const std::map<size_t, Result>& values) {
    std::set<std::string> keys;
    bool unavailable = false;
    for (auto i : op.deps) {
        const auto& v = values.at(i);
        unavailable |= !v.available;
        for (auto& [k, _] : v.signals)
            keys.insert(k);
    }
    if (keys.empty() && unavailable)
        return missing();
    Result out;
    for (auto& k : keys) {
        bool yes = false, no = false, unknown = false;
        Signal s;
        Json evidence = Json::array();
        for (auto i : op.deps) {
            const auto& v = values.at(i);
            auto it = v.signals.find(k);
            Truth a = !v.available ? Unknown
                                   : (it == v.signals.end() ? (op.op == "conflict" ? Unknown : No)
                                                            : it->second.value);
            yes |= a == Yes;
            no |= a == No;
            unknown |= a == Unknown;
            if (it != v.signals.end()) {
                if (!s.object)
                    s.object = it->second.object;
                evidence.push_back(it->second.facts);
            }
        }
        if (op.op == "all")
            s.value = no ? No : (unknown ? Unknown : Yes);
        else
            s.value = yes ? Yes : (unknown ? Unknown : No);
        s.facts = {{"inputs", evidence}};
        if (op.op == "conflict") {
            s.value = yes && no ? Yes : (unknown ? Unknown : No);
            s.facts["conflict"] = s.value == Yes;
        }
        out.signals[k] = std::move(s);
    }
    return out;
}
// One identity domain plus any number of explicit scene conditions. A
// negative is decisive, an expired/invalid condition can never imply recovery.
Result gate(const Node& op, const std::map<size_t, Result>& values) {
    Result out = values.at(op.deps.front());
    if (!out.available)
        return out;
    Json conditions = Json::array();
    bool no = false, unknown = false;
    for (size_t n = 1; n < op.deps.size(); ++n) {
        const auto& v = values.at(op.deps[n]);
        auto it = v.signals.find("scene");
        if (!v.available || it == v.signals.end()) {
            unknown = true;
            continue;
        }
        no |= it->second.value == No;
        unknown |= it->second.value == Unknown;
        conditions.push_back(it->second.facts);
    }
    for (auto& [_, s] : out.signals) {
        if (no || s.value == No)
            s.value = No;
        else if (unknown)
            s.value = Unknown;
        s.facts["conditions"] = conditions;
    }
    return out;
}

Result compare(const Node& n, const Result& input, Millis now) {
    auto& a = n.args;
    const auto& s = input.signals.at("scene");
    auto r = s.facts;
    if (s.value != Yes || now - r.at("sample_pts").get<Millis>() > a.at("max_age_ms").get<Millis>()) {
        return scene(Unknown, {{"reason", "STALE_OR_INVALID"}});
    }
    Millis time = r.at("sample_pts");
    r["age_ms"] = now - time;
    if (n.op == "state_is") {
        const auto& states = a.at("states");
        const bool ok = std::find(states.begin(), states.end(), r.at("state")) != states.end();
        return scene(truth(ok), std::move(r));
    }
    const auto value = r.at("value").get<double>();
    double measured = value;
    if (a.at("metric") != "value") {
        if (!r.contains("previous_value"))
            return scene(Unknown);
        Millis interval = time - r.at("previous_pts").get<Millis>();
        if (interval <= 0 || interval > a.at("max_interval_ms").get<Millis>())
            return scene(Unknown);
        measured = value - r.at("previous_value").get<double>();
        if (a.at("metric") == "rate")
            measured *= 1000. / interval;
        if (!std::isfinite(measured))
            return scene(Unknown);
    }
    auto target = a.at("threshold").get<double>();
    auto& op = a.at("relation");
    const bool ok = op == "gt"   ? measured > target
                    : op == "ge" ? measured >= target
                    : op == "lt" ? measured < target
                    : op == "le" ? measured <= target
                    : op == "eq" ? measured == target
                                 : measured != target;
    r["comparison"] = {
        {"metric", a.at("metric")}, {"result", measured}, {"relation", op}, {"threshold", target}};
    return scene(truth(ok), std::move(r));
}

Result roi(Result in, const Json& a, const Frame& f) {
    const auto model = a.at("model").get<std::string>();
    double floor = a.at("score");
    for (auto& [key, s] : in.signals) {
        if (s.value != Yes)
            continue;
        if (!s.object || !f.evaluated.contains(model) || !s.object->attributes.contains(model)) {
            s.value = Unknown;
            continue;
        }
        const auto& attr = s.object->attributes.at(model);
        s.facts["roi"] = attr;
        if (attr.contains("evaluated")) {
            if (!attr.at("evaluated").get<bool>()) {
                s.value = Unknown;
                continue;
            }
            s.value = No;
            for (const auto& child : f.objects) {
                if (child.model != model || !child.observed ||
                    child.label != a.at("label").get<std::string>() ||
                    !child.attributes.contains("parent") || child.attributes.at("parent") != key)
                    continue;
                if (child.score < floor) {
                    s.value = Unknown;
                    continue;
                }
                s.facts["child"] = {{"label", child.label}, {"score", child.score}, {"box", child.box}};
                s.value = Yes;
                break;
            }
        } else if (!attr.value("valid", true) || attr.value("score", 0.) < floor)
            s.value = Unknown;
        else if (attr.contains("text"))
            s.value = truth(!attr.at("text").get<std::string>().empty() &&
                            (a.at("text").is_null() || a.at("text") == attr.at("text")));
        else
            s.value = truth(a.at("label") == attr.at("label"));
    }
    return in;
}
Result extension(Result in, const Json& a, const Plan& p, const Frame& f, Memory& memory) {
    const auto& config = a.at("implementation");
    const std::string digest = config.at("digest");
    auto& runner = p.extensions.at(digest);
    auto items = Json::array();
    std::set<std::string> requested;
    for (auto& [key, signal] : in.signals) {
        if (signal.value != Yes)
            continue; // Never elevate an absent or uncertain upstream.
        signal.value = Unknown;
        if (items.size() >= a.at("max_items").get<size_t>())
            continue;
        if (a.contains("pose") && (!signal.object || signal.object->pose.size() != 17 ||
                                   !signal.object->attributes.contains(a.at("pose").get<std::string>())))
            continue;
        auto previous = memory.plugin_state.find(key);
        Json input = {
            {"key", key},
            {"facts", signal.facts},
            {"memory", previous == memory.plugin_state.end() ? Json::object() : previous->second}};
        if (signal.object)
            input["object"] = *signal.object;
        items.push_back(std::move(input));
        requested.insert(key);
    }
    memory.plugin_state.clear();
    if (items.empty())
        return in;
    auto result =
        runner->run({{"frame", f.stamp()}, {"params", config.at("params")}, {"items", std::move(items)}});
    if (result.is_null())
        return in;
    auto invalid = [&]() {
        runner->reject();
        return std::move(in);
    };
    if (!result.is_object() || !result.contains("items") || !result.at("items").is_array())
        return invalid();
    // Validate the entire reply before applying any changes to subjects.
    const auto& answers = result.at("items");
    for (const auto& r : answers) {
        if (!r.is_object() || !r.contains("key") || !r.at("key").is_string() ||
            !requested.erase(r.at("key").get<std::string>()) || !r.contains("match") ||
            (!r.at("match").is_boolean() && !r.at("match").is_null()))
            return invalid();
        for (auto key : {"facts", "memory"})
            if (r.contains(key) && (!r.at(key).is_object() || r.at(key).dump().size() > 4096))
                return invalid();
    }
    if (!requested.empty())
        return invalid();
    for (const auto& r : answers) {
        auto key = r.at("key").get<std::string>();
        auto& signal = in.signals.at(key);
        if (!r.at("match").is_null()) {
            signal.value = truth(r.at("match").get<bool>());
            if (r.contains("memory"))
                memory.plugin_state[key] = r.at("memory");
        }
        signal.facts["extension"] = {{"digest", digest}, {"facts", r.value("facts", Json::object())}};
    }
    return in;
}

Result clusters(const Result& in, const Json& a, Memory& mem, Millis now) {
    if (!in.available)
        return missing();
    std::erase_if(mem.tracks, [&](auto& e) { return now - e.second.seen > a.at("ttl_ms").get<Millis>(); });
    struct Pair {
        double cost;
        std::string src, id;
    };
    std::vector<Pair> choices;
    for (auto& [key, s] : in.signals)
        if (s.value == Yes && s.object) {
            for (auto& [id, t] : mem.tracks) {
                if (t.label != s.object->label)
                    continue;
                double overlap = iou(t.region, s.object->box),
                       d = distance(t.region.center(), s.object->box.center());
                if (overlap >= a.at("iou").get<double>() || d <= a.at("distance").get<double>())
                    choices.push_back({1 - overlap + d, key, id});
            }
        }
    std::stable_sort(choices.begin(), choices.end(), [](auto& x, auto& y) { return x.cost < y.cost; });
    std::map<std::string, std::string> paired;
    std::set<std::string> assigned;
    for (auto& c : choices)
        if (!paired.contains(c.src) && assigned.insert(c.id).second)
            paired[c.src] = c.id;
    Result out;
    for (auto& [key, s] : in.signals)
        if (s.object && s.value == Yes) {
            auto id = paired.contains(key)
                          ? paired.at(key)
                          : "area-" + std::to_string(now) + "-" + std::to_string(++mem.counter);
            auto& t = mem.tracks[id];
            t.region = s.object->box;
            t.seen = now;
            t.label = s.object->label;
            out.signals[id] = s;
        }
    return out;
}
Result ppe(Result people, const Json& a, const Frame& f) {
    auto model = a.at("model").get<std::string>();
    if (!f.evaluated.contains(model))
        return missing();
    bool head = a.at("part") == "head";
    struct Match {
        double cost;
        const Object* item;
    };
    std::map<std::string, std::vector<Match>> candidates;
    std::set<std::string> ambiguous;
    for (auto& o : f.objects) {
        if (!o.observed || o.model != model || o.score < a.at("score").get<double>() ||
            (a.at("positive") != o.label && a.at("negative") != o.label))
            continue;
        std::vector<std::pair<double, std::string>> near;
        for (auto& [key, s] : people.signals) {
            if (!s.object || s.value != Yes || s.object->box.h < a.at("min_height").get<double>())
                continue;
            if (o.attributes.contains("parent") && o.attributes.at("parent") != key)
                continue;
            auto body = s.object->box;
            Point center = o.box.center();
            double u = (center.x - body.x) / body.w, v = (center.y - body.y) / body.h;
            if (u < .07 || u > .93 || (head ? (v < -.05 || v > .31) : (v < .20 || v > .72)))
                continue;
            if (head && (o.box.h / body.h > .44 || o.box.w / body.w > .96))
                continue;
            double cost = std::hypot((u - .5) * .8, (v - (head ? .11 : .43)) * 2);
            near.emplace_back(cost, key);
        }
        if (near.empty())
            continue;
        std::sort(near.begin(), near.end());
        if (near.size() > 1 && near[1].first - near[0].first < a.at("ambiguity").get<double>()) {
            for (auto& [dist, id] : near)
                if (dist - near[0].first < a.at("ambiguity").get<double>())
                    ambiguous.insert(id);
            continue;
        }
        candidates[near[0].second].push_back({near[0].first, &o});
    }
    for (auto& [key, s] : people.signals) {
        if (s.value != Yes)
            continue;
        auto& matches = candidates[key];
        if (matches.empty() || ambiguous.contains(key)) {
            s.value = Unknown;
            continue;
        }
        bool positive = false, negative = false;
        auto best = matches.front();
        for (auto& match : matches) {
            positive |= a.at("positive") == match.item->label;
            negative |= a.at("negative") == match.item->label;
            if (match.cost < best.cost)
                best = match;
        }
        s.value = positive && negative ? Unknown : truth(negative);
        if (s.value != Unknown)
            s.facts["association"] = {
                {"label", best.item->label}, {"box", best.item->box}, {"score", best.item->score}};
    }
    return people;
}
void crossing(Signal& s, Track& t, Point p, const Json& a, Millis now) {
    Point l = a.at("line").at(0).get<Point>(), r = a.at("line").at(1).get<Point>();
    double d = signed_distance(l, r, p);
    int sign = d > a.at("band").get<double>() ? 1 : (d < -a.at("band").get<double>() ? -1 : 0);
    s.value = No;
    if (t.side == 0) {
        if (sign) {
            t.side = sign;
            t.side_anchor = p;
        }
        return;
    }
    // Intersect consecutive raw samples, including samples exactly on the
    // line. Joining the last two points outside the dead band cuts corners.
    double last = signed_distance(l, r, t.previous);
    if (!t.touched && last * t.side > 0 && d * t.side <= 0) {
        t.touched = true;
        auto hit = cross_segment(l, r, t.previous, p);
        t.valid_cross = bool(hit);
        if (hit)
            t.intersection = *hit;
    }
    if (!sign)
        return;
    if (sign == t.side) {
        t.touched = false;
        t.valid_cross = false;
        if (std::abs(d) >= a.at("rearm").get<double>())
            t.armed = true;
        if (std::abs(d) > std::abs(signed_distance(l, r, t.side_anchor)))
            t.side_anchor = p;
        return;
    }
    std::string dir = sign > 0 ? "positive" : "negative";
    Millis& last_hit = sign > 0 ? t.last_positive : t.last_negative;
    bool enough = std::abs(d - signed_distance(l, r, t.side_anchor)) >= a.at("distance").get<double>();
    if (!enough)
        return;
    if (t.armed && t.valid_cross && (a.at("direction") == "both" || a.at("direction") == dir) &&
        (last_hit < 0 || now - last_hit >= a.at("dedup_ms").get<Millis>())) {
        s.value = Yes;
        s.facts["direction"] = dir;
        s.facts["intersection"] = t.intersection;
        last_hit = now;
    }
    t.side = sign;
    t.side_anchor = p;
    t.armed = std::abs(d) >= a.at("rearm").get<double>();
    t.touched = t.valid_cross = false;
}

void posture(const std::string& op, Signal& s, Track& t, const Json& a, const Frame& frame) {
    auto& person = *s.object;
    if (person.pose.size() != 17 || !person.attributes.contains(a.at("pose").get<std::string>())) {
        t = Track{};
        s.value = Unknown;
        return;
    }
    auto valid = [&](int k) { return person.pose[k].score >= a.at("visibility").get<double>(); };
    auto pos = [&](int k) { return person.pose[k].point; };
    if (op == "gesture") {
        auto tool = a.at("model").get<std::string>();
        const auto probe = person.attributes.find(tool);
        const bool no_crop = a.value("person_crops", false) &&
                             (probe == person.attributes.end() || !probe->second.value("evaluated", false));
        if (!frame.evaluated.contains(tool) || no_crop || !valid(0) || (!valid(9) && !valid(10))) {
            s.value = Unknown;
            return;
        }
        s.value = No;
        auto face = pos(0);
        for (auto& o : frame.objects) {
            if (!o.observed || o.model != tool || a.at("label") != o.label ||
                o.score < a.at("score").get<double>())
                continue;
            if (o.attributes.contains("parent") && o.attributes.at("parent") != person.track)
                continue;
            Point obj = o.box.center();
            int owners = 0;
            for (auto& other : frame.objects)
                if (other.model == person.model && other.label == "person" && other.box.contains(obj))
                    owners++;
            if (owners > 1 && person.box.contains(obj)) {
                s.value = Unknown;
                continue;
            }
            if (!o.attributes.contains("parent") && !person.box.contains(obj))
                continue;
            for (int hand : {9, 10})
                if (valid(hand)) {
                    auto wrist = pos(hand);
                    double h = person.box.h;
                    auto offset = [&](Point p) {
                        return std::hypot((p.x - wrist.x) * frame.width / frame.height, p.y - wrist.y);
                    };
                    if (offset(obj) > .12 * h)
                        continue;
                    bool close = offset(face) < .23 * h;
                    if (!close && (a.at("action") == "smoking" || wrist.y > person.box.y + .63 * h))
                        continue;
                    s.facts["hand"] = wrist;
                    s.facts["object"] = o.box;
                    s.facts["face"] = face;
                    s.value = Yes;
                    return;
                }
        }
    } else if (op == "fall") {
        if (!valid(5) || !valid(6) || !valid(11) || !valid(12)) {
            t = Track{};
            s.value = Unknown;
            return;
        }
        Point shoulder{(pos(5).x + pos(6).x) / 2, (pos(5).y + pos(6).y) / 2};
        Point hip{(pos(11).x + pos(12).x) / 2, (pos(11).y + pos(12).y) / 2};
        double horizontal = std::abs(hip.x - shoulder.x) * frame.width,
               vertical = std::abs(hip.y - shoulder.y) * frame.height;
        bool upright = hip.y > shoulder.y && vertical > 1.6 * horizontal;
        bool lying =
            horizontal > 1.6 * vertical && person.box.w * frame.width > 1.12 * person.box.h * frame.height;
        if (upright) {
            t.motion_since = frame.pts;
            t.anchor = shoulder;
            t.was_up = true;
            t.dropped = false;
            s.value = No;
        } else if (lying) {
            if (t.was_up && frame.pts - t.motion_since <= a.at("window_ms").get<Millis>() &&
                shoulder.y - t.anchor.y >= a.at("drop").get<double>())
                t.dropped = true;
            s.value = truth(!a.at("require_transition").get<bool>() || t.dropped);
            s.facts["posture"] = t.dropped ? "fall_transition" : "lying";
        } else
            s.value = Unknown;
    } else {
        Point l = a.at("line").at(0).get<Point>(), r = a.at("line").at(1).get<Point>();
        if (!valid(11) || !valid(12) || (!valid(9) && !valid(10))) {
            t = Track{};
            s.value = Unknown;
            return;
        }
        Point hips{(pos(11).x + pos(12).x) / 2, (pos(11).y + pos(12).y) / 2};
        double d = signed_distance(l, r, hips), band = a.at("distance");
        int side = d > band ? 1 : (d < -band ? -1 : 0);
        if (t.motion_since >= 0 && frame.pts - t.motion_since > a.at("window_ms").get<Millis>()) {
            t.touched = false;
            t.valid_cross = false;
            t.motion_since = -1;
        }
        if (t.side && !t.touched) {
            auto on_fence = [&](Point hand) {
                auto dx = r.x - l.x, dy = r.y - l.y;
                auto relative = ((hand.x - l.x) * dx + (hand.y - l.y) * dy) / (dx * dx + dy * dy);
                return relative >= 0 && relative <= 1 && std::abs(signed_distance(l, r, hand)) <= band;
            };
            for (int hand : {9, 10})
                if (valid(hand) && on_fence(pos(hand))) {
                    t.touched = true;
                    t.motion_since = frame.pts;
                }
        }
        if (t.touched && cross_segment(l, r, t.anchor, hips))
            t.valid_cross = true;
        s.value = truth(side && side == -t.side && t.touched && t.valid_cross);
        if (side && side != t.side) {
            t.side = side;
            t.touched = t.valid_cross = false;
        }
        t.anchor = hips;
    }
}
Result motion(Result in, const Node& n, const Binding& b, Memory& mem, const Frame& f) {
    const auto& a = n.args;
    auto now = f.pts;
    std::erase_if(mem.tracks, [&](auto& e) {
        return now - e.second.seen > b.max_gap_ms ||
               ((n.op == "hold" || n.op == "fall" || n.op == "climb") && !in.signals.contains(e.first));
    });
    for (auto& [key, s] : in.signals) {
        if (s.value != Yes) {
            mem.tracks.erase(key);
            continue;
        }
        if (key.starts_with("@")) {
            s.value = Unknown;
            continue;
        }
        auto& t = mem.tracks[key];
        auto p = s.object ? s.object->box.foot() : Point{};
        if (t.seen < 0) {
            t.first = now;
            t.anchor = t.previous = p;
        }
        t.hits++;
        if (n.op == "cross")
            crossing(s, t, p, a, now);
        else if (n.op == "direction") {
            auto& trail = t.history;
            trail.emplace_back(now, p);
            auto span = a.at("window_ms").get<Millis>();
            while (trail.size() > 1 && trail[1].first <= now - span)
                trail.pop_front();
            auto [time, origin] = trail.front();
            s.value = No;
            if (now - time >= span && distance(origin, p) >= a.at("distance").get<double>()) {
                double deg = std::atan2((p.y - origin.y) * f.height, (p.x - origin.x) * f.width) * 180. /
                             std::numbers::pi;
                s.value =
                    truth(diff_deg(deg, a.at("degrees").get<double>()) <= a.at("tolerance").get<double>());
                s.facts["degrees"] = std::fmod(deg + 360, 360);
                s.facts["from"] = origin;
                s.facts["to"] = p;
            }
        } else if (n.op == "stationary") {
            double drift = distance(t.anchor, p);
            if (drift > a.at("radius").get<double>()) {
                s.value = No;
                t.anchor = p;
            }
            s.facts["drift"] = drift;
        } else if (n.op == "hold") {
            s.value =
                truth(t.hits >= a.at("hits").get<int>() && now - t.first >= a.at("hold_ms").get<Millis>());
        } else if (n.op == "attribute") {
            auto name = a.at("model").get<std::string>();
            if (!s.object || !s.object->attributes.contains(name)) {
                s.value = Unknown;
            } else {
                auto& attr = s.object->attributes.at(name);
                s.value = attr.at("score").get<double>() >= a.at("score").get<double>()
                              ? truth(attr.at("label") == a.at("label"))
                              : Unknown;
                s.facts["attribute"] = attr;
            }
        } else if (s.object)
            posture(n.op, s, t, a, f);
        else
            s.value = Unknown;
        t.previous = p;
        t.seen = now;
    }
    return in;
}
Result occupancy(const Result& in, const Json& a) {
    auto zone = a.at("zone").get<Polygon>();
    // Area union, not sum of boxes; overlapping objects must not double count.
    int pixels = 0, hits = 0;
    for (int y = 0; y < 96; y++)
        for (int x = 0; x < 160; x++) {
            Point p{(x + .5) / 160, (y + .5) / 96};
            if (!contains(zone, p))
                continue;
            pixels++;
            for (auto& [_, s] : in.signals)
                if (s.object && s.value == Yes && s.object->box.contains(p)) {
                    hits++;
                    break;
                }
        }
    if (!pixels)
        return missing();
    return scene(truth(double(hits) / pixels >= a.at("fraction").get<double>()),
                 {{"fraction", double(hits) / pixels}});
}
Result sequence(const Node& n, const std::map<size_t, Result>& values, Memory& m, const Frame& f) {
    std::vector<const Signal*> steps;
    for (auto id : n.deps) {
        auto& r = values.at(id);
        if (!r.available || !r.signals.contains("scene") || r.signals.at("scene").value == Unknown) {
            m = Memory{};
            return missing();
        }
        steps.push_back(&r.signals.at("scene"));
    }
    auto reset = [&](const std::string& status) {
        auto result = scene(Yes, {{"result", status}, {"steps", m.trail}, {"expected", m.step + 1}});
        m = Memory{};
        m.await_empty = status != "COMPLETED";
        return result;
    };
    if (m.began >= 0 && f.pts - m.began > n.args.at("timeout_ms").get<Millis>())
        return reset("TIMEOUT");
    if (m.previous.empty())
        m.previous.resize(steps.size());
    std::vector<std::set<std::string>> actors;
    for (auto* s : steps)
        actors.push_back(s->facts.value("tracks", std::set<std::string>{}));
    auto previous = std::exchange(m.previous, actors);
    if (m.await_empty) {
        if (m.previous.front().empty())
            m.await_empty = false;
        return scene(No);
    }
    const bool departure = n.args.at("departure_step").get<bool>();
    const bool leaving = departure && m.step == steps.size() - 1;
    if (m.step > 0 && departure) {
        bool still_here = false;
        for (auto& id : m.actors)
            still_here |= m.previous[0].contains(id);
        if (still_here)
            m.absence = 0;
        else if (++m.absence < n.args.value("departure_hits", 2))
            return scene(No);
        else if (!leaving)
            return reset("MISSING_STEP");
        if (still_here && leaving)
            return scene(No);
        if (!still_here && !m.previous.front().empty())
            return reset("IDENTITY_CHANGED");
    }
    auto& current = *steps[m.step];
    if (current.value == Yes) {
        auto ids = m.previous[m.step];
        if (m.step == 0) {
            if (ids.empty() || !previous[0].empty())
                return scene(No);
            m.actors = ids;
            m.began = f.pts;
        } else if (!leaving) {
            // A person already present before arrival cannot prove later entry.
            std::erase_if(ids, [&](const auto& id) {
                return previous[m.step].contains(id) ||
                       (n.args.at("same_actor").get<bool>() && !m.actors.contains(id));
            });
            if (ids.empty())
                return scene(No);
        }
        m.trail.push_back({{"index", m.step + 1}, {"frame", f.stamp()}, {"actors", ids}});
        if (++m.step == steps.size())
            return reset("COMPLETED");
    } else if (m.step > 0) {
        for (size_t i = m.step + 1; i < steps.size(); i++)
            if (steps[i]->value == Yes && !m.previous[i].empty() && previous[i].empty())
                return reset("OUT_OF_ORDER");
    }
    return scene(No);
}
} // namespace

Result Program::evaluate(const Plan& p, const Binding& b, const Frame& f, const Observations& feed) {
    std::map<size_t, Result> values;
    for (auto i : b.steps) {
        const auto& n = p.nodes[i];
        auto& a = n.args;
        auto& dst = values[i];
        auto& memory = nodes[i];
        if (n.op == "objects")
            dst = select(a, f);
        else if (n.op == "reading" || n.op == "device") {
            auto it = feed.find(a.at("point").get<std::string>());
            if (it == feed.end() || !it->second.reading.at("valid").get<bool>())
                dst = scene(Unknown);
            else {
                auto facts = it->second.reading;
                facts["sample_pts"] = it->second.pts;
                facts.erase("previous_pts");
                facts.erase("previous_value");
                if (it->second.previous_value) {
                    facts["previous_pts"] = it->second.previous_pts;
                    facts["previous_value"] = *it->second.previous_value;
                }
                dst = scene(Yes, std::move(facts));
            }
        } else if (n.op == "compare" || n.op == "state_is")
            dst = compare(n, values.at(n.deps.front()), f.pts);
        else if (n.op == "gate")
            dst = gate(n, values);
        else if (n.op == "quality") {
            auto reasons = a.at("reasons").get<std::set<std::string>>();
            for (auto& reason : f.faults)
                if (reasons.empty() || reasons.contains(reason))
                    dst.signals[reason] = {Yes, nullptr, {{"reason", reason}}};
        } else if (n.op == "inspect")
            dst = scene(Yes, {{"prompt", a.at("prompt")}});
        else if (n.op == "sequence")
            dst = sequence(n, values, memory, f);
        else if (n.op == "all" || n.op == "any" || n.op == "conflict")
            dst = join(n, values);
        else {
            const auto& in = values.at(n.deps.at(0));
            if (!in.available) {
                memory = Memory{};
                dst = missing();
                continue;
            }
            if (n.op == "extension")
                dst = extension(in, a, p, f, memory);
            else if (n.op == "inside")
                dst = inside(in, a);
            else if (n.op == "count")
                dst = count(in, a);
            else if (n.op == "clusters")
                dst = clusters(in, a, memory, f.pts);
            else if (n.op == "occupancy")
                dst = occupancy(in, a);
            else if (n.op == "roi")
                dst = roi(in, a, f);
            else if (n.op == "associate")
                dst = ppe(in, a, f);
            else if (n.op == "not") {
                dst = in;
                for (auto& [_, s] : dst.signals)
                    if (s.value != Unknown)
                        s.value = s.value == Yes ? No : Yes;
            } else
                dst = motion(in, n, b, memory, f);
        }
    }
    return std::move(values.at(b.root));
}
} // namespace ais::logic
