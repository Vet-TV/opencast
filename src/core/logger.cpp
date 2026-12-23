#include "core/logger.hpp"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <deque>
#include <mutex>
#include <sstream>

namespace opencast {

namespace {
constexpr size_t kMaxEntries = 500;
std::mutex g_mutex;
std::deque<LogEntry> g_entries;
LogLevel g_min_level = LogLevel::Info;
bool g_stderr_enabled = true;

std::string current_timestamp() {
    using namespace std::chrono;
    auto now = system_clock::now();
    auto secs = system_clock::to_time_t(now);
    auto ms = duration_cast<milliseconds>(now.time_since_epoch()) % 1000;
    std::tm tm_buf{};
    localtime_r(&secs, &tm_buf);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d.%03lld",
                  tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec,
                  static_cast<long long>(ms.count()));
    return buf;
}
} // namespace

const char* log_level_name(LogLevel level) {
    switch (level) {
        case LogLevel::Debug: return "DEBUG";
        case LogLevel::Info:  return "INFO";
        case LogLevel::Warn:  return "WARN";
        case LogLevel::Error: return "ERROR";
    }
    return "INFO";
}

Logger& Logger::instance() {
    static Logger logger;
    return logger;
}

void Logger::set_min_level(LogLevel level) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_min_level = level;
}

void Logger::set_stderr_enabled(bool enabled) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_stderr_enabled = enabled;
}

void Logger::log(LogLevel level, const std::string& category, const std::string& message) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (static_cast<int>(level) < static_cast<int>(g_min_level)) {
        return;
    }
    LogEntry entry{current_timestamp(), level, category, message};
    g_entries.push_back(entry);
    while (g_entries.size() > kMaxEntries) {
        g_entries.pop_front();
    }
    if (g_stderr_enabled) {
        std::fprintf(stderr, "[%s] [%s] [%s] %s\n",
                     entry.timestamp.c_str(),
                     log_level_name(level),
                     category.c_str(),
                     message.c_str());
        std::fflush(stderr);
    }
}

std::vector<LogEntry> Logger::recent_entries(size_t max_count) const {
    std::lock_guard<std::mutex> lock(g_mutex);
    size_t count = max_count < g_entries.size() ? max_count : g_entries.size();
    std::vector<LogEntry> out;
    out.reserve(count);
    auto start = g_entries.end() - static_cast<std::ptrdiff_t>(count);
    for (auto it = start; it != g_entries.end(); ++it) {
        out.push_back(*it);
    }
    return out;
}

std::string Logger::format_recent(size_t max_count) const {
    auto entries = recent_entries(max_count);
    std::ostringstream oss;
    for (const auto& e : entries) {
        oss << "[" << e.timestamp << "] [" << log_level_name(e.level)
            << "] [" << e.category << "] " << e.message << "\n";
    }
    return oss.str();
}

void Logger::clear() {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_entries.clear();
}

} // namespace opencast
