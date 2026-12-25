// engine/include/hosohoso/log.hpp: the line each level renders. The writes
// themselves are one call each to stderr.
#include "hosohoso/log.hpp"

#include <cstdio>
#include <string>

namespace {

int failures = 0;

void is(const std::string &got, const std::string &want, const char *what) {
  const bool ok = got == want;
  std::printf("log %-52s %s\n", what, ok ? "ok" : "FAILED   <-- WRONG");
  if (!ok) {
    std::printf("   got  %s\n   want %s\n", got.c_str(), want.c_str());
    ++failures;
  }
}

} // namespace

int main() {
  using hosohoso::log::Level;
  using hosohoso::log::render;
  is(render(Level::info, "hosohoso generate", "session is up (engine %s)",
            "1.2"),
     "hosohoso generate: session is up (engine 1.2)\n",
     "info keeps the tag and has no marker");
  is(render(Level::warning, "hosohoso serve", "RAM %d MiB low", 512),
     "hosohoso serve: warning: RAM 512 MiB low\n",
     "warning marker after the tag");
  is(render(Level::error, "hosohoso generate", "cannot open %s", "x.hosohoso"),
     "hosohoso generate: error: cannot open x.hosohoso\n",
     "error marker after the tag");
  is(render(Level::error, "hosohoso", "kernel: %s", "bad"),
     "hosohoso: error: kernel: bad\n", "a line of no area");
  is(render(Level::warning, "hosohoso-bench", "NVML is unavailable"),
     "hosohoso-bench: warning: NVML is unavailable\n", "a tool's own tag");
  is(render(Level::info, "hosohoso load", "plan %s%s %llu", "copy ", "cuda1",
            4096ull),
     "hosohoso load: plan copy cuda1 4096\n",
     "a parsed progress line is unchanged");
  is(render(Level::info, "hosohoso serve", "%.0f%% of %lld", 12.0, 7ll),
     "hosohoso serve: 12% of 7\n", "percent signs");
  is(render(Level::info, "hosohoso", "%s", ""), "hosohoso: \n",
     "an empty message");
  const std::string longer(1500, 'x');
  is(render(Level::error, "hosohoso generate", "%s", longer.c_str()),
     "hosohoso generate: error: " + longer + "\n",
     "a message longer than the first buffer");
  is(render(Level::info, "hosohoso serve", "two\nlines"),
     "hosohoso serve: two\nlines\n", "an inner newline is kept");
  is(hosohoso::log::line(Level::warning, "hosohoso mtp", "text"),
     "hosohoso mtp: warning: text", "line() has no newline");

  // parse() reads back what render() wrote, and the older forms
  const auto parsed = [](const std::string &l) {
    hosohoso::log::Parsed p;
    if (!hosohoso::log::parse(l, p))
      return std::string("not a log line");
    return std::string(p.level == Level::error     ? "error"
                       : p.level == Level::warning ? "warning"
                                                   : "info") +
           "|" + p.tag + "|" + p.text;
  };
  is(parsed("hosohoso generate: error: no GPU"),
     "error|hosohoso generate|no GPU", "parse: error");
  is(parsed("hosohoso serve: warning: low RAM"),
     "warning|hosohoso serve|low RAM", "parse: warning");
  is(parsed("hosohoso load: cuda0 1 2"), "info|hosohoso load|cuda0 1 2",
     "parse: info");
  is(parsed("hosohoso: error: kernel: bad"), "error|hosohoso|kernel: bad",
     "parse: no area");
  is(parsed("hosohoso-bench: warning: NVML"), "warning|hosohoso-bench|NVML",
     "parse: a tool's tag");
  is(parsed("hosohoso error: old form"), "error|hosohoso|old form",
     "parse: older error form");
  is(parsed("hosohoso warning: old form"), "warning|hosohoso|old form",
     "parse: older warning form");
  is(parsed("hosohoso serve: no error here"),
     "info|hosohoso serve|no error here", "parse: the word error is no marker");
  is(parsed("CUDA error: out of memory"), "not a log line",
     "parse: a line of another writer");
  is(parsed("hosohoso (ms/window): x"), "not a log line",
     "parse: odd characters in the tag");
  return failures == 0 ? 0 : 1;
}
