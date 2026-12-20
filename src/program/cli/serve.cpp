#include "serve.hpp"

#include "swaggifier/log.hpp"
#include "swaggifier/platform/file.hpp"
#include "swaggifier/platform/process.hpp"
#include "swaggifier/platform/system.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>

namespace swaggifier::program::cli {

/// `swaggifier serve --config FILE` or `swaggifier serve MODEL.swaggifier [--python PY] [server args...]`: runs the Python server
/// over this binary.  The server gets `--engine-bin` and the arguments with their model and config paths made absolute;
/// a MODEL.swaggifier argument stands for `--model MODEL.swaggifier`.
/// Only returns on failure.
int serve_subcommand(int argc, char** argv) {
    std::string python;
    std::vector<std::string> extra;
    bool have_model = false;
    // the working directory changes below: the paths the server reads must not depend on it
    auto absolute = [](const std::string& path) {
        std::string real;
        if (!swaggifier::platform::absolute_path(path, real)) {
            swaggifier::log::error("swaggifier serve", "cannot open %s", path.c_str());
            std::exit(1);
        }
        return real;
    };
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) { swaggifier::log::error("swaggifier serve", "%s needs a value", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        // the `--config=FILE` and `--model=FILE` spellings take the same path handling as the two-word forms
        auto joined = [&](const char* flag) -> const char* {
            const size_t n = std::strlen(flag);
            return a.size() > n && a.compare(0, n, flag) == 0 && a[n] == '=' ? a.c_str() + n + 1 : nullptr;
        };
        if (const char* v = joined("--model")) { extra.insert(extra.end(), {"--model", absolute(v)}); have_model = true; }
        else if (const char* v = joined("--config")) extra.insert(extra.end(), {"--config", absolute(v)});
        else if (a == "--python") python = value();
        else if (a == "--model") { extra.insert(extra.end(), {a, absolute(value())}); have_model = true; }
        else if (a == "--config") extra.insert(extra.end(), {a, absolute(value())});
        // only the first argument can be MODEL.swaggifier; a later bare word is the value of the option before it
        else if (i == 2 && !have_model && !a.empty() && a[0] != '-') { extra.insert(extra.end(), {"--model", absolute(a)}); have_model = true; }
        else extra.push_back(a);
    }
    if (extra.empty()) {
        swaggifier::log::error("swaggifier", "usage: swaggifier serve --config FILE | MODEL.swaggifier [--python PY] [server args...]");
        return 2;
    }
    const std::string exe = swaggifier::platform::module_path();
    if (exe.empty()) { swaggifier::log::error("swaggifier serve", "cannot find this binary"); return 1; }
    const std::string src_dir = swaggifier::platform::install_root();
    if (src_dir.empty()) { swaggifier::log::error("swaggifier serve", "cannot find the directory above this binary"); return 1; }
    if (python.empty()) python = swaggifier::platform::python_interpreter(src_dir);
    if (swaggifier::platform::set_working_dir(src_dir) != 0) {
        swaggifier::log::error("swaggifier serve", "cannot enter %s", src_dir.c_str());
        return 1;
    }
    std::vector<std::string> args = {python, "-m", "serve.server", "--engine-bin", exe};
    args.insert(args.end(), extra.begin(), extra.end());
    // Does not return when it works. Windows has no exec, so this process waits for the server and ends with the
    // server's exit code. Reaching the line below means the server never started, and errno says why.
    swaggifier::platform::exec_replacing(args);
    swaggifier::log::error("swaggifier serve", "cannot run %s: %s", python.c_str(), std::strerror(errno));
    return 1;
}

}  // namespace swaggifier::program::cli
