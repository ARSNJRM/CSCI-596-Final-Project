#pragma once
#include <cctype>
#include <cstdint>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace ising {

// Small JSON reader for the frozen project config; no external JSON library is
// needed on the cluster. It rejects malformed input rather than guessing.
struct Json {
    enum Kind { object, array, string, number, boolean, null_value } kind = null_value;
    std::map<std::string, Json> fields;
    std::vector<Json> items;
    std::string text;
    double numeric = 0;
    bool flag = false;
    const Json& at(const std::string& key) const {
        auto it = fields.find(key);
        if (kind != object || it == fields.end()) throw std::runtime_error("missing JSON key: " + key);
        return it->second;
    }
    const Json* get(const std::string& key) const {
        if (kind != object) throw std::runtime_error("expected JSON object");
        auto it = fields.find(key);
        return it == fields.end() ? nullptr : &it->second;
    }
    double as_number() const {
        if (kind != number) throw std::runtime_error("expected JSON number");
        return numeric;
    }
    std::string as_string() const {
        if (kind != string) throw std::runtime_error("expected JSON string");
        return text;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string source) : source_(std::move(source)) {}
    Json parse() { Json v = value(); space(); if (pos_ != source_.size()) fail(); return v; }
private:
    void space() { while (pos_ < source_.size() && std::isspace(static_cast<unsigned char>(source_[pos_]))) ++pos_; }
    void fail() const { throw std::runtime_error("invalid JSON near byte " + std::to_string(pos_)); }
    bool take(char c) { space(); if (pos_ < source_.size() && source_[pos_] == c) { ++pos_; return true; } return false; }
    void expect(char c) { if (!take(c)) fail(); }
    std::string quoted() {
        expect('"'); std::string out;
        while (pos_ < source_.size()) {
            char c = source_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ == source_.size()) fail();
                char e = source_[pos_++];
                if (e == 'n') c = '\n'; else if (e == 't') c = '\t';
                else if (e == 'r') c = '\r';
                else if (e == '"' || e == '\\' || e == '/') c = e;
                else fail();
            }
            out += c;
        }
        fail(); return {};
    }
    Json value() {
        space(); if (pos_ == source_.size()) fail(); Json v;
        char c = source_[pos_];
        if (c == '{') {
            v.kind = Json::object; ++pos_; if (take('}')) return v;
            do { std::string key = quoted(); expect(':');
                if (!v.fields.emplace(key, value()).second) throw std::runtime_error("duplicate JSON key: " + key);
            } while (take(',')); expect('}'); return v;
        }
        if (c == '[') {
            v.kind = Json::array; ++pos_; if (take(']')) return v;
            do { v.items.push_back(value()); } while (take(',')); expect(']'); return v;
        }
        if (c == '"') { v.kind = Json::string; v.text = quoted(); return v; }
        if (c == 't' && source_.compare(pos_, 4, "true") == 0) { pos_ += 4; v.kind = Json::boolean; v.flag = true; return v; }
        if (c == 'f' && source_.compare(pos_, 5, "false") == 0) { pos_ += 5; v.kind = Json::boolean; return v; }
        if (c == 'n' && source_.compare(pos_, 4, "null") == 0) { pos_ += 4; return v; }
        size_t start = pos_;
        if (c == '-') ++pos_;
        while (pos_ < source_.size() && std::isdigit(static_cast<unsigned char>(source_[pos_]))) ++pos_;
        if (pos_ < source_.size() && source_[pos_] == '.') { ++pos_; while (pos_ < source_.size() && std::isdigit(static_cast<unsigned char>(source_[pos_]))) ++pos_; }
        if (pos_ < source_.size() && (source_[pos_] == 'e' || source_[pos_] == 'E')) {
            ++pos_; if (pos_ < source_.size() && (source_[pos_] == '+' || source_[pos_] == '-')) ++pos_;
            while (pos_ < source_.size() && std::isdigit(static_cast<unsigned char>(source_[pos_]))) ++pos_;
        }
        if (pos_ == start) fail();
        try { size_t used = 0; v.numeric = std::stod(source_.substr(start, pos_ - start), &used);
              if (used != pos_ - start) fail(); } catch (...) { fail(); }
        v.kind = Json::number; return v;
    }
    std::string source_;
    size_t pos_ = 0;
};

inline int json_int(const Json& v) {
    double n = v.as_number();
    if (n < 0 || n > 2147483647 || n != static_cast<int>(n))
        throw std::runtime_error("expected nonnegative JSON integer");
    return static_cast<int>(n);
}

struct TemperatureTask { int id; double T; int sweeps; };
struct RunConfig {
    int L, burnin;
    uint64_t seed;
    double q;
    bool random_init;
    std::string output_dir;
    std::vector<TemperatureTask> tasks;
};

inline RunConfig load_config(const std::string& path, bool plan) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open config: " + path);
    std::string source((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    Json root = JsonParser(source).parse();
    RunConfig c;
    c.L = json_int(root.at("L"));
    c.burnin = json_int(root.at("burnin_sweeps"));
    c.q = root.at("q").as_number();
    double seed = root.at("master_seed").as_number();
    if (seed < 0 || seed > 9007199254740991.0 || seed != static_cast<uint64_t>(seed))
        throw std::runtime_error("master_seed must be an exact nonnegative integer up to 2^53-1");
    c.seed = static_cast<uint64_t>(seed);
    std::string init = root.at("init").as_string();
    if (init != "rand" && init != "up") throw std::runtime_error("init must be rand or up");
    c.random_init = init == "rand";
    c.output_dir = root.at("output_dir").as_string();
    if (c.output_dir.empty()) throw std::runtime_error("output_dir is empty");
    int default_sweeps = 0;
    const Json* count = root.get(plan ? "production_sweeps" : "pilot_sweeps");
    if (count) default_sweeps = json_int(*count);
    const Json& temps = root.at("temperatures");
    if (temps.kind != Json::array || temps.items.empty()) throw std::runtime_error("temperatures must be a nonempty array");
    std::set<int> ids;
    for (const Json& t : temps.items) {
        TemperatureTask task{json_int(t.at("temperature_id")), t.at("T").as_number(), default_sweeps};
        if (const Json* n = t.get("sweeps")) task.sweeps = json_int(*n);
        if (task.T <= 0 || task.sweeps <= 0 || !ids.insert(task.id).second)
            throw std::runtime_error("invalid temperature, sweeps, or duplicate temperature_id");
        c.tasks.push_back(task);
    }
    if (c.L < 2 || c.L % 2 || c.q != 0.5)
        throw std::runtime_error("L must be even and q must be the frozen value 0.5");
    return c;
}

} // namespace ising
