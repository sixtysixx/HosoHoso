// include/swaggifier/log.hpp: the line each level renders. The writes themselves are one call each to stderr.
#include "swaggifier/log.hpp"

#include <cstdio>
#include <string>

namespace {

int failures = 0;

void is(const std::string& got, const std::string& want, const char* what) {
    const bool ok = got == want;
    std::printf("log %-52s %s\n", what, ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) {
        std::printf("   got  %s\n   want %s\n", got.c_str(), want.c_str());
        ++failures;
    }
}

}  // namespace

int main() {
    using swaggifier::log::Level;
    using swaggifier::log::render;
    is(render(Level::info, "swaggifier generate", "session is up (engine %s)", "1.2"),
       "swaggifier generate: session is up (engine 1.2)\n", "info keeps the tag and has no marker");
    is(render(Level::warning, "swaggifier serve", "RAM %d MiB low", 512), "swaggifier serve: warning: RAM 512 MiB low\n",
       "warning marker after the tag");
    is(render(Level::error, "swaggifier generate", "cannot open %s", "x.swaggifier"),
       "swaggifier generate: error: cannot open x.swaggifier\n", "error marker after the tag");
    is(render(Level::error, "swaggifier", "kernel: %s", "bad"), "swaggifier: error: kernel: bad\n", "a line of no area");
    is(render(Level::warning, "swaggifier-bench", "NVML is unavailable"), "swaggifier-bench: warning: NVML is unavailable\n",
       "a tool's own tag");
    is(render(Level::info, "swaggifier load", "plan %s%s %llu", "copy ", "cuda1", 4096ull),
       "swaggifier load: plan copy cuda1 4096\n", "a parsed progress line is unchanged");
    is(render(Level::info, "swaggifier serve", "%.0f%% of %lld", 12.0, 7ll), "swaggifier serve: 12% of 7\n", "percent signs");
    is(render(Level::info, "swaggifier", "%s", ""), "swaggifier: \n", "an empty message");
    const std::string longer(1500, 'x');
    is(render(Level::error, "swaggifier generate", "%s", longer.c_str()), "swaggifier generate: error: " + longer + "\n",
       "a message longer than the first buffer");
    is(render(Level::info, "swaggifier serve", "two\nlines"), "swaggifier serve: two\nlines\n", "an inner newline is kept");
    is(swaggifier::log::line(Level::warning, "swaggifier mtp", "text"), "swaggifier mtp: warning: text", "line() has no newline");

    // parse() reads back what render() wrote, and the older forms
    const auto parsed = [](const std::string& l) {
        swaggifier::log::Parsed p;
        if (!swaggifier::log::parse(l, p)) return std::string("not a log line");
        return std::string(p.level == Level::error ? "error" : p.level == Level::warning ? "warning" : "info") + "|" +
               p.tag + "|" + p.text;
    };
    is(parsed("swaggifier generate: error: no GPU"), "error|swaggifier generate|no GPU", "parse: error");
    is(parsed("swaggifier serve: warning: low RAM"), "warning|swaggifier serve|low RAM", "parse: warning");
    is(parsed("swaggifier load: cuda0 1 2"), "info|swaggifier load|cuda0 1 2", "parse: info");
    is(parsed("swaggifier: error: kernel: bad"), "error|swaggifier|kernel: bad", "parse: no area");
    is(parsed("swaggifier-bench: warning: NVML"), "warning|swaggifier-bench|NVML", "parse: a tool's tag");
    is(parsed("swaggifier error: old form"), "error|swaggifier|old form", "parse: older error form");
    is(parsed("swaggifier warning: old form"), "warning|swaggifier|old form", "parse: older warning form");
    is(parsed("swaggifier serve: no error here"), "info|swaggifier serve|no error here", "parse: the word error is no marker");
    is(parsed("CUDA error: out of memory"), "not a log line", "parse: a line of another writer");
    is(parsed("swaggifier (ms/window): x"), "not a log line", "parse: odd characters in the tag");
    return failures == 0 ? 0 : 1;
}
