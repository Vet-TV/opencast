#pragma once

#include <string>
#include <vector>
#include <cstdint>

namespace opencast {

enum class LogLevel {
    Debug = 0,
    Info = 1,
    Warn = 2,
    Error = 3,
};

struct LogEntry {
    std::string timestamp;
    LogLevel level;
    std::string category;
    std::string message;
};

class Logger {
public:
    static Logger& instance();

    void set_min_level(LogLevel level);
    void set_stderr_enabled(bool enabled);
    void log(LogLevel level, const std::string& category, const std::string& message);

    std::vector<LogEntry> recent_entries(size_t max_count = 200) const;
    std::string format_recent(size_t max_count = 200) const;
    void clear();

private:
    Logger() = default;
};

const char* log_level_name(LogLevel level);

} // namespace opencast

#define OC_LOG_DEBUG(cat, msg) ::opencast::Logger::instance().log(::opencast::LogLevel::Debug, (cat), (msg))
#define OC_LOG_INFO(cat, msg)  ::opencast::Logger::instance().log(::opencast::LogLevel::Info,  (cat), (msg))
#define OC_LOG_WARN(cat, msg)  ::opencast::Logger::instance().log(::opencast::LogLevel::Warn,  (cat), (msg))
#define OC_LOG_ERROR(cat, msg) ::opencast::Logger::instance().log(::opencast::LogLevel::Error, (cat), (msg))
