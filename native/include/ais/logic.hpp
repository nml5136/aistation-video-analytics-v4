#pragma once
#include "ais/core.hpp"
#include <deque>

namespace ais::logic {
// Strong Kleene semantics. An unavailable branch cannot produce a negative
// observation by accident, even when a negation or a zero-count follows.
enum class Truth { No, Yes, Unknown };
inline Truth truth(bool value) {
    return value ? Truth::Yes : Truth::No;
}
struct Signal {
    Truth value{Truth::Unknown};
    const Object* object{};
    Json facts = Json::object();
};
struct Result {
    bool available{true};
    std::map<std::string, Signal> signals;
};
struct Track {
    Millis seen{-1}, first{-1}, last_positive{-1}, last_negative{-1}, motion_since{-1};
    Point previous{}, anchor{}, side_anchor{}, intersection{};
    int side{}, hits{};
    bool touched{}, valid_cross{}, armed{true}, was_up{}, dropped{};
    Box region;
    std::string label;
    std::deque<std::pair<Millis, Point>> history;
};
struct Memory {
    std::map<std::string, Track> tracks;
    uint64_t counter{};
    size_t step{};
    int absence{};
    bool await_empty{};
    Millis began{-1};
    std::set<std::string> actors;
    std::vector<std::set<std::string>> previous;
    Json trail = Json::array();
    std::map<std::string, Json> plugin_state;
};
struct Observation {
    Millis pts{-1};
    Json reading;
    Millis previous_pts{-1};
    std::optional<double> previous_value;
};
using Observations = std::map<std::string, Observation>;

struct Program {
    std::map<size_t, Memory> nodes;
    void gap() { nodes.clear(); }
    Result evaluate(const Plan&, const Binding&, const Frame&, const Observations&);
};
bool on_shift(const Json& schedule, Millis utc);
} // namespace ais::logic
