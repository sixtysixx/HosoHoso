#include "serve.hpp"

#include "hosohoso/log.hpp"
#include "hosohoso/platform/file.hpp"
#include "hosohoso/platform/process.hpp"
#include "hosohoso/platform/system.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>

namespace hosohoso::program::cli {

/// `hosohoso serve --config FILE` or `hosohoso serve MODEL.hosohoso [--python
/// PY] [server args...]`: runs the Python server over this binary.  The server
/// gets `--engine-bin` and the arguments with their model and config paths made
/// absolute; a MODEL.hosohoso argument stands for `--model MODEL.hosohoso`.
/// Only returns on failure.
int serve_subcommand(int argc, char **argv) {
  std::string python;
  std::vector<std::string> extra;
  bool have_model = false;
  // the working directory changes below: the paths the server reads must not
  // depend on it
  auto absolute = [](const std::string &path) {
    std::string real;
    if (!hosohoso::platform::absolute_path(path, real)) {
      hosohoso::log::error("hosohoso serve", "cannot open %s", path.c_str());
      std::exit(1);
    }
    return real;
  };
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) {
        hosohoso::log::error("hosohoso serve", "%s needs a value", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    // the `--config=FILE` and `--model=FILE` spellings take the same path
    // handling as the two-word forms
    auto joined = [&](const char *flag) -> const char * {
      const size_t n = std::strlen(flag);
      return a.size() > n && a.compare(0, n, flag) == 0 && a[n] == '='
                 ? a.c_str() + n + 1
                 : nullptr;
    };
    if (const char *v = joined("--model")) {
      extra.insert(extra.end(), {"--model", absolute(v)});
      have_model = true;
    } else if (const char *v = joined("--config"))
      extra.insert(extra.end(), {"--config", absolute(v)});
    else if (a == "--python")
      python = value();
    else if (a == "--model") {
      extra.insert(extra.end(), {a, absolute(value())});
      have_model = true;
    } else if (a == "--config")
      extra.insert(extra.end(), {a, absolute(value())});
    // only the first argument can be MODEL.hosohoso; a later bare word is the
    // value of the option before it
    else if (i == 2 && !have_model && !a.empty() && a[0] != '-') {
      extra.insert(extra.end(), {"--model", absolute(a)});
      have_model = true;
    } else
      extra.push_back(a);
  }
  if (extra.empty()) {
    hosohoso::log::error("hosohoso",
                         "usage: hosohoso serve --config FILE | MODEL.hosohoso "
                         "[--python PY] [server args...]");
    return 2;
  }
  const std::string exe = hosohoso::platform::module_path();
  if (exe.empty()) {
    hosohoso::log::error("hosohoso serve", "cannot find this binary");
    return 1;
  }
  const std::string src_dir = hosohoso::platform::install_root();
  if (src_dir.empty()) {
    hosohoso::log::error("hosohoso serve",
                         "cannot find the directory above this binary");
    return 1;
  }
  if (python.empty())
    python = hosohoso::platform::python_interpreter(src_dir);
  if (hosohoso::platform::set_working_dir(src_dir) != 0) {
    hosohoso::log::error("hosohoso serve", "cannot enter %s", src_dir.c_str());
    return 1;
  }
  std::vector<std::string> args = {python, "-m", "server.server",
                                   "--engine-bin", exe};
  args.insert(args.end(), extra.begin(), extra.end());
  // Does not return when it works. Windows has no exec, so this process waits
  // for the server and ends with the server's exit code. Reaching the line
  // below means the server never started, and errno says why.
  hosohoso::platform::exec_replacing(args);
  hosohoso::log::error("hosohoso serve", "cannot run %s: %s", python.c_str(),
                       std::strerror(errno));
  return 1;
}

} // namespace hosohoso::program::cli
