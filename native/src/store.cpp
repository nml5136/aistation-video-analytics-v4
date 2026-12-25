#include "ais/store.hpp"
#include "storage.hpp"
#include <condition_variable>
#include <deque>
#include <mutex>
#include <sqlite3.h>
#include <thread>
#include <variant>

namespace ais {
namespace {
void run(sqlite3* db, const char* sql) {
    if (sqlite3_exec(db, sql, nullptr, nullptr, nullptr) != SQLITE_OK)
        throw std::runtime_error(std::string("SQLite: ") + sqlite3_errmsg(db));
}
struct Statement {
    sqlite3* db;
    sqlite3_stmt* stmt{};
    int index = 0;
    Statement(sqlite3* store, const char* sql) : db(store) {
        if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK)
            throw std::runtime_error(sqlite3_errmsg(db));
    }
    ~Statement() { sqlite3_finalize(stmt); }
    void bind(std::string_view value) {
        require(sqlite3_bind_text(stmt, ++index, value.data(), int(value.size()), SQLITE_TRANSIENT) ==
                    SQLITE_OK,
                "bind text");
    }
    void bind(int64_t value) { require(sqlite3_bind_int64(stmt, ++index, value) == SQLITE_OK, "bind int"); }
    void optional(std::string_view v) {
        if (v.empty())
            require(sqlite3_bind_null(stmt, ++index) == SQLITE_OK, "bind null");
        else
            bind(v);
    }
    bool execute() {
        require(index == sqlite3_bind_parameter_count(stmt), "SQL argument count");
        if (sqlite3_step(stmt) != SQLITE_DONE)
            throw std::runtime_error(sqlite3_errmsg(db));
        return sqlite3_changes(db) > 0;
    }
};
struct Clip {
    Scope scope;
    std::string token, path;
    Millis duration;
};
struct ClipFailure {
    Scope scope;
    std::string token, reason;
};
using Entry = std::variant<Report, Clip, ClipFailure>;
} // namespace

struct Store::Impl {
    fs::path home;
    size_t capacity;
    std::unique_ptr<sqlite3, decltype(&sqlite3_close)> db{nullptr, &sqlite3_close};
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<Entry> queue;
    bool stopping{};
    uint64_t persisted{};
    std::string error;
    std::thread worker;
    uint64_t queued{}, committed{}, duplicates{}, image_failures{}, traces{}, high_water{};
    struct Totals {
        uint64_t count{}, duplicates{}, images{}, traces{};
    };
    Impl(fs::path path, size_t limit) : home(std::move(path)), capacity(limit) {
        fs::create_directories(home);
        sqlite3* out = nullptr;
        int rc =
            sqlite3_open_v2((home / "events.db").c_str(), &out,
                            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, nullptr);
        db.reset(out);
        require(rc == SQLITE_OK, "cannot open event database");
        sqlite3_busy_timeout(out, 5000);
        run(out, storage_sql);
        Statement version(out, "SELECT version FROM storage_version WHERE name='ais-events'");
        require(sqlite3_step(version.stmt) == SQLITE_ROW && sqlite3_column_int(version.stmt, 0) == 1,
                "unsupported event schema");
        worker = std::thread([this] { loop(); });
    }
    ~Impl() {
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        ready.notify_all();
        worker.join();
    }
    void write(const ClipFailure& clip, Totals&) {
        Statement row(db.get(), "INSERT INTO clip_failures(token,tenant,graph,test,reason,stored_ms) "
                                "VALUES(?,?,?,?,?,?) ON CONFLICT(token) DO NOTHING");
        row.bind(clip.token);
        row.bind(clip.scope.tenant);
        row.bind(clip.scope.graph);
        row.bind(clip.scope.test);
        row.bind(clip.reason);
        row.bind(now_ms());
        row.execute();
    }
    void write(const Clip& clip, Totals&) {
        Statement row(db.get(), "INSERT INTO clips(token,tenant,graph,test,path,duration_ms,stored_ms) "
                                "VALUES(?,?,?,?,?,?,?) ON CONFLICT(token) DO NOTHING");
        row.bind(clip.token);
        row.bind(clip.scope.tenant);
        row.bind(clip.scope.graph);
        row.bind(clip.scope.test);
        row.bind(clip.path);
        row.bind(clip.duration);
        row.bind(now_ms());
        row.execute();
    }
    void write(const Report& report, Totals& n) {
        auto& key = report.scope;
        auto& f = report.frame;
        auto source = f.at("source").get<std::string>(), session = f.at("session").get<std::string>();
        auto pts = f.at("pts_ms").get<Millis>(), utc = f.at("utc_ms").get<Millis>();
        auto seq = f.at("seq").get<int64_t>();
        auto frame_columns = [&](Statement& row) {
            row.bind(key.tenant);
            row.bind(key.graph);
            row.bind(key.test);
            row.bind(report.revision);
            row.bind(source);
            row.bind(session);
            row.bind(seq);
            row.bind(pts);
        };
        if (!report.trace.is_null()) {
            require(key.test, "trace denied for live namespace");
            Statement row(
                db.get(),
                "INSERT INTO trace(tenant,graph,test,revision,source,session,seq,pts_ms,frame,facts) "
                "VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(tenant,graph,test,source,session,revision,seq) DO "
                "NOTHING");
            frame_columns(row);
            row.bind(f.dump());
            row.bind(report.trace.dump());
            if (row.execute())
                ++n.traces;
        }
        std::string jpg;
        if (!report.jpeg.empty()) {
            auto digest = sha256(report.jpeg);
            auto rel = fs::path("evidence") / key.str() / digest.substr(0, 2) / (digest + ".jpg");
            try {
                if (!fs::exists(home / rel))
                    write_atomic(home / rel, report.jpeg);
                jpg = rel.string();
            } catch (const std::exception&) {
                ++n.images;
            }
        }
        // Late context is append-only. The event and first JPEG have already
        // been committed to the outbox; review cannot delay the first alert.
        if (!report.follow_jpeg.empty()) {
            auto digest = sha256(report.follow_jpeg);
            auto rel = fs::path("evidence") / key.str() / digest.substr(0, 2) / (digest + ".jpg");
            bool saved = true;
            try {
                if (!fs::exists(home / rel))
                    write_atomic(home / rel, report.follow_jpeg);
            } catch (const std::exception&) {
                ++n.images;
                saved = false;
            }
            if (saved)
                for (auto& [id, last] : report.follow) {
                    Statement insert(db.get(),
                                     "INSERT OR IGNORE INTO review_frames SELECT id,?,? FROM events WHERE "
                                     "id=? AND session=? AND revision=? AND pts_ms<?");
                    insert.bind(pts);
                    insert.bind(rel.string());
                    insert.bind(id);
                    insert.bind(session);
                    insert.bind(report.revision);
                    insert.bind(pts);
                    insert.execute();
                    if (last) {
                        Statement ready(db.get(), "UPDATE review_jobs SET due_ms=? WHERE event_id=? AND "
                                                  "status='READY' AND attempts=0");
                        ready.bind(now_ms());
                        ready.bind(id);
                        ready.execute();
                    }
                }
        }
        for (auto& record : report.records) {
            auto data = record.json();
            data["frame"] = f;
            if (record.evidence && jpg.empty())
                data["body"]["evidence_error"] = "NO_JPEG";
            Statement row(
                db.get(),
                "INSERT INTO events(id,tenant,graph,test,revision,source,session,seq,pts_ms,utc_ms,"
                "binding,code,kind,transition,subject,payload,evidence,clip,stored_ms) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO NOTHING");
            row.bind(record.id);
            frame_columns(row);
            row.bind(utc);
            row.bind(record.binding);
            row.bind(record.code);
            row.bind(record.kind);
            row.bind(record.transition);
            row.bind(record.subject);
            row.bind(data.dump());
            row.optional(record.evidence ? jpg : "");
            row.optional(record.record ? report.clip : "");
            row.bind(now_ms());
            if (!row.execute()) {
                ++n.duplicates;
                continue;
            }
            ++n.count;
            if (record.review) {
                auto policy = record.body.value("review_policy", Json::object());
                int remaining = policy.value("before_frames", 3);
                auto spacing = policy.value("spacing_ms", 1000);
                auto cutoff = pts - spacing;
                for (auto it = report.context.rbegin(); it != report.context.rend() && remaining > 0;
                     ++it) {
                    const auto& preview = *it;
                    if (preview.pts > cutoff || preview.jpeg.empty())
                        continue;
                    --remaining;
                    cutoff = preview.pts - spacing;
                    auto digest = sha256(preview.jpeg);
                    auto rel = fs::path("evidence") / key.str() / digest.substr(0, 2) / (digest + ".jpg");
                    try {
                        if (!fs::exists(home / rel))
                            write_atomic(home / rel, preview.jpeg);
                    } catch (const std::exception&) {
                        ++n.images;
                        continue;
                    }
                    Statement insert(db.get(), "INSERT OR IGNORE INTO review_frames VALUES(?,?,?)");
                    insert.bind(record.id);
                    insert.bind(preview.pts);
                    insert.bind(rel.string());
                    insert.execute();
                }
                Statement job(db.get(),
                              "INSERT INTO review_jobs(id,event_id,status,task,due_ms,error,updated_ms) "
                              "VALUES(?,?,?,?,?,?,?)");
                job.bind(sha256(record.id + "/review"));
                job.bind(record.id);
                job.bind(jpg.empty() ? "UNAVAILABLE" : "READY");
                job.bind(record.body.value("prompt", "event"));
                job.bind(now_ms() + (policy.value("after_frames", 0) > 0 ? 5500 : 0));
                job.optional(jpg.empty() ? "evidence unavailable" : "");
                job.bind(now_ms());
                job.execute();
            }
            if (record.kind == "reading" || record.kind == "device") {
                Statement cur(
                    db.get(),
                    "INSERT INTO "
                    "last_reading(tenant,test,graph,point,last_event,good_event,utc_ms,calibration) "
                    "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(tenant,test,graph,point) DO UPDATE SET "
                    "last_event=excluded.last_event,good_event=CASE WHEN "
                    "last_reading.calibration=excluded.calibration THEN "
                    "COALESCE(excluded.good_event,last_reading.good_event) ELSE excluded.good_event "
                    "END,utc_ms=excluded.utc_ms,"
                    "calibration=excluded.calibration WHERE excluded.utc_ms>=last_reading.utc_ms");
                cur.bind(key.tenant);
                cur.bind(key.test);
                cur.bind(key.graph);
                cur.bind(record.subject);
                cur.bind(record.id);
                cur.optional(record.body.value("valid", false) ? record.id : "");
                cur.bind(utc);
                cur.bind(record.body.at("calibration").get<std::string>());
                cur.execute();
            }
        }
    }
    void loop() {
        while (true) {
            std::deque<Entry> entries;
            {
                std::unique_lock guard(mutex);
                ready.wait(guard, [this] { return stopping || !queue.empty(); });
                if (queue.empty() && stopping)
                    break;
                for (int i = 0; i < 32 && !queue.empty(); i++) {
                    entries.push_back(std::move(queue.front()));
                    queue.pop_front();
                }
            }
            ready.notify_all();
            try {
                Totals n;
                run(db.get(), "BEGIN IMMEDIATE");
                for (auto& entry : entries)
                    std::visit([&](const auto& item) { write(item, n); }, entry);
                run(db.get(), "COMMIT");
                {
                    std::lock_guard guard(mutex);
                    persisted += entries.size();
                    committed += n.count;
                    duplicates += n.duplicates;
                    image_failures += n.images;
                    traces += n.traces;
                }
                ready.notify_all();
            } catch (const std::exception& e) {
                sqlite3_exec(db.get(), "ROLLBACK", nullptr, nullptr, nullptr);
                {
                    std::lock_guard guard(mutex);
                    error = e.what();
                    stopping = true;
                }
                ready.notify_all();
                break;
            }
        }
    }
    void push(Entry job) {
        std::unique_lock guard(mutex);
        if (!ready.wait_for(guard, std::chrono::milliseconds(200),
                            [this] { return stopping || queue.size() < capacity; }))
            throw std::runtime_error("outbox saturated: ingestion stopped");
        if (stopping)
            throw std::runtime_error(error.empty() ? "outbox closed" : error);
        queue.push_back(std::move(job));
        ++queued;
        high_water = std::max<uint64_t>(high_water, queue.size());
        guard.unlock();
        ready.notify_all();
    }
};
Store::Store(fs::path home, size_t capacity) : p(std::make_unique<Impl>(std::move(home), capacity)) {}
Store::~Store() = default;
void Store::push(Report report) {
    p->push(std::move(report));
}
void Store::clip(const Scope& key, std::string token, std::string file, Millis duration) {
    p->push(Clip{key, std::move(token), std::move(file), duration});
}
void Store::reject_clip(const Scope& key, std::string token, std::string reason) {
    p->push(ClipFailure{key, std::move(token), std::move(reason)});
}
void Store::drain() {
    std::unique_lock lock(p->mutex);
    // Other graphs may keep writing. Wait only for the prefix submitted so far.
    const auto until = p->queued;
    p->ready.wait(lock, [this, until] { return p->persisted >= until || !p->error.empty(); });
    if (!p->error.empty())
        throw std::runtime_error(p->error);
}
Json Store::metrics() const {
    std::lock_guard lock(p->mutex);
    return {{"queued", p->queued},
            {"persisted", p->persisted},
            {"pending", p->queued - p->persisted},
            {"max_pending", p->high_water},
            {"committed", p->committed},
            {"duplicates", p->duplicates},
            {"evidence_failures", p->image_failures},
            {"trace_frames", p->traces},
            {"failed", !p->error.empty()}};
}
} // namespace ais
