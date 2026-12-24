package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/wailsapp/wails/v3/pkg/application"
)

type CompressRequest struct {
	Model          string  `json:"model"`
	Out            string  `json:"out"`
	TargetBpw      float64 `json:"targetBpw"`
	LlamaDir       string  `json:"llamaDir"`
	Speed          bool    `json:"speed"`
	Quality4Bit    bool    `json:"quality4Bit"`
	Asymmetric     bool    `json:"asymmetric"`
	Safeguards     bool    `json:"safeguards"`
	Ple            bool    `json:"ple"`
	RoutingStats   string  `json:"routingStats"`
	Awq            bool    `json:"awq"`
	GptqStats      string  `json:"gptqStats"`
	FlashAttention bool    `json:"flashAttention"`
	KvCache        bool    `json:"kvCache"`
	Imatrix        string  `json:"imatrix"`
	Calibration    string  `json:"calibration"`
	AblDirection   string  `json:"ablDirection"`
	AblLayer       int     `json:"ablLayer"`
	AblStrength    float64 `json:"ablStrength"`
}

type HosoHosoRequest struct {
	Backend        string `json:"backend"`
	HosoHosoDir    string `json:"hosohosoDir"`
	Checkpoint     string `json:"checkpoint"`
	HosoHosoModels string `json:"hosohosoModels"`
	PackOut        string `json:"packOut"`
	Mq8            bool   `json:"dq8"`
}

type HFDownloadRequest struct {
	RepoID   string `json:"repoId"`
	Filename string `json:"filename"`
	DestDir  string `json:"destDir"`
}

// doneEvent is the payload of the Wails "done" event.
type doneEvent struct {
	Success bool   `json:"success"`
	Error   string `json:"error,omitempty"`
}

type AppService struct {
	mu  sync.Mutex
	cmd *exec.Cmd
}

// lineWriter splits child output into lines and emits each as a Wails "log" event.
type lineWriter struct {
	mu  sync.Mutex
	buf []byte
}

func emitLog(line string) {
	app := application.Get()
	if app == nil || app.Event == nil {
		return
	}
	app.Event.EmitEvent(&application.CustomEvent{Name: "log", Data: line})
}

func emitDone(success bool, errStr string) {
	app := application.Get()
	if app == nil || app.Event == nil {
		return
	}
	app.Event.EmitEvent(&application.CustomEvent{Name: "done", Data: doneEvent{Success: success, Error: errStr}})
}

func (w *lineWriter) Write(p []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.buf = append(w.buf, p...)
	for {
		idx := bytes.IndexByte(w.buf, '\n')
		if idx < 0 {
			break
		}
		line := strings.TrimRight(string(w.buf[:idx]), "\r")
		w.buf = w.buf[idx+1:]
		emitLog(line)
	}
	return len(p), nil
}

func (w *lineWriter) flush() {
	w.mu.Lock()
	defer w.mu.Unlock()
	if len(w.buf) > 0 {
		emitLog(strings.TrimRight(string(w.buf), "\r\n"))
		w.buf = nil
	}
}

func (s *AppService) run(cmd *exec.Cmd) error {
	w := &lineWriter{}
	cmd.Stdout = w
	cmd.Stderr = w
	s.mu.Lock()
	s.cmd = cmd
	s.mu.Unlock()
	err := cmd.Run()
	w.flush()
	s.mu.Lock()
	if s.cmd == cmd {
		s.cmd = nil
	}
	s.mu.Unlock()
	if err != nil {
		emitDone(false, err.Error())
		return err
	}
	emitDone(true, "")
	return nil
}

func (s *AppService) Stop() error {
	s.mu.Lock()
	cmd := s.cmd
	s.cmd = nil
	s.mu.Unlock()
	if cmd == nil || cmd.Process == nil {
		return nil
	}
	err := cmd.Process.Kill()
	if err != nil && !errors.Is(err, os.ErrProcessDone) {
		return err
	}
	return nil
}

func findAutoCompress() (string, error) {
	exeDir, _ := os.Executable()
	cwd, _ := os.Getwd()
	roots := []string{filepath.Dir(exeDir), cwd}
	seen := map[string]bool{}
	for _, root := range roots {
		cur := root
		for i := 0; i < 7; i++ {
			for _, rel := range []string{
				filepath.Join("tools", "hosohoso", "compression", "auto_compress.py"),
				filepath.Join("compression", "auto_compress.py"),
				"auto_compress.py",
			} {
				c := filepath.Join(cur, rel)
				if seen[c] {
					continue
				}
				seen[c] = true
				if _, err := os.Stat(c); err == nil {
					return filepath.Abs(c)
				}
			}
			parent := filepath.Dir(cur)
			if parent == cur {
				break
			}
			cur = parent
		}
	}
	return "", errors.New("auto_compress.py not found in ancestor search (expected tools/hosohoso/compression/auto_compress.py)")
}

// findVenvPython walks up from start looking for a project .venv Python interpreter.
func findVenvPython(start string) string {
	dir, err := filepath.Abs(start)
	if err != nil {
		return ""
	}
	for i := 0; i < 7; i++ {
		candidates := []string{
			filepath.Join(dir, ".venv", "Scripts", "python.exe"),
			filepath.Join(dir, ".venv", "bin", "python"),
		}
		for _, candidate := range candidates {
			if st, err := os.Stat(candidate); err == nil && !st.IsDir() {
				return candidate
			}
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			break
		}
		dir = parent
	}
	return ""
}

// pythonCommand runs Python in the project environment: `uv run [extra...] python ...` when uv is on PATH,
// otherwise the .venv Python found walking up from startDir.
func pythonCommand(startDir string, extra []string, pythonArgs ...string) (*exec.Cmd, error) {
	if uv, err := exec.LookPath("uv"); err == nil {
		args := append([]string{"run"}, extra...)
		args = append(args, "python")
		args = append(args, pythonArgs...)
		return exec.Command(uv, args...), nil
	}
	if py := findVenvPython(startDir); py != "" {
		return exec.Command(py, pythonArgs...), nil
	}
	return nil, errors.New("uv not found on PATH and no .venv Python found: install uv or create .venv in the HosoHoso directory")
}

func (s *AppService) Compress(req CompressRequest) error {
	script, err := findAutoCompress()
	if err != nil {
		return err
	}
	out := req.Out
	if out == "" {
		modelBase := filepath.Base(strings.TrimRight(req.Model, "/"))
		out = strings.TrimSuffix(modelBase, ".gguf") + "-hosoquantize.gguf"
		if !filepath.IsAbs(out) && !strings.HasPrefix(out, "models") {
			out = filepath.Join("models", out)
		}
	}
	args, err := compressArgs(req, script, out)
	if err != nil {
		return err
	}
	cmd, err := pythonCommand(filepath.Dir(script), nil, args...)
	if err != nil {
		return err
	}
	cmd.Dir = filepath.Dir(script)
	return s.run(cmd)
}

func abliterateOutPath(out string) string {
	return strings.TrimSuffix(out, ".gguf") + ".abliterated.gguf"
}

func compressArgs(req CompressRequest, script, out string) ([]string, error) {
	var args []string
	args = append(args, script, "--model", req.Model, "--out", out, "--target-bpw", fmt.Sprintf("%f", req.TargetBpw))
	if req.LlamaDir != "" {
		args = append(args, "--llama-dir", req.LlamaDir)
	}
	if req.Speed {
		args = append(args, "--speed")
	}
	if req.Quality4Bit {
		args = append(args, "--quality-4bit")
	}
	if req.Asymmetric {
		args = append(args, "--asymmetric")
	}
	if req.Safeguards {
		args = append(args, "--safeguards")
	}
	if req.Ple {
		args = append(args, "--ple")
	}
	if req.RoutingStats != "" {
		args = append(args, "--routing-stats", req.RoutingStats)
	}
	if req.Awq {
		args = append(args, "--awq")
	}
	if req.GptqStats != "" {
		args = append(args, "--gptq-stats", req.GptqStats)
	}
	if req.FlashAttention {
		args = append(args, "--flash-attention")
	}
	if req.KvCache {
		args = append(args, "--kv-cache")
	}
	if req.Imatrix != "" {
		args = append(args, "--imatrix", req.Imatrix)
	}
	if req.Calibration != "" {
		args = append(args, "--calibration", req.Calibration)
	}
	if req.AblDirection != "" {
		args = append(args, "--abliterate-direction", req.AblDirection, "--abliterate-layer", fmt.Sprintf("%d", req.AblLayer), "--abliterate-strength", fmt.Sprintf("%f", req.AblStrength), "--abliterate-out", abliterateOutPath(out))
	}
	return args, nil
}

func (s *AppService) hosohosoRoot(req HosoHosoRequest) (string, error) {
	if req.HosoHosoDir != "" {
		return filepath.Abs(req.HosoHosoDir)
	}
	exeDir, _ := os.Executable()
	candidates := []string{filepath.Dir(exeDir)}
	cwd, _ := os.Getwd()
	cur := cwd
	for i := 0; i < 6; i++ {
		candidates = append(candidates, cur)
		parent := filepath.Dir(cur)
		if parent == cur {
			break
		}
		cur = parent
	}
	for _, c := range candidates {
		if _, err := os.Stat(filepath.Join(c, "CMakeLists.txt")); err == nil {
			return filepath.Abs(c)
		}
	}
	return cwd, nil
}

func (s *AppService) hosohosoPack(req HosoHosoRequest) string {
	if req.PackOut != "" {
		return req.PackOut
	}
	base := filepath.Base(req.Checkpoint)
	if base == "" || base == "." {
		base = "model"
	}
	suffix := "-NVFP4"
	if req.Mq8 {
		suffix += "-DQ8"
	}
	name := base + suffix + ".hosohoso"
	if req.HosoHosoDir != "" {
		return filepath.Join(req.HosoHosoDir, "models", name)
	}
	return filepath.Join("models", name)
}

// qwen4TextTypes matches Q4.TEXT_TYPES in tools/convert/qwen4moe_spec.py:
// the checkpoints that accept --dense-i8 and --head-i8.
var qwen4TextTypes = map[string]bool{
	"qwen4_moe":      true,
	"qwen4_moe_text": true,
	"qwen4_exp":      true,
	"qwen4_exp_text": true,
	"qwen4":          true,
	"qwen4_text":     true,
}

// checkpointModelType returns config.json's model_type for a checkpoint dir, or "".
func checkpointModelType(dir string) string {
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return ""
	}
	var cfg struct {
		ModelType string `json:"model_type"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return ""
	}
	return cfg.ModelType
}

// convertArgs builds the convert.py arguments for a checkpoint directory or GGUF file.
func convertArgs(req HosoHosoRequest, checkpoint, pack string) []string {
	args := []string{}
	if checkpoint == "" {
		return args
	}
	isGGUF := strings.HasSuffix(strings.ToLower(checkpoint), ".gguf")
	if isGGUF {
		args = append(args, "--gguf", checkpoint)
	} else {
		args = append(args, "--checkpoint", checkpoint)
	}
	args = append(args, "--out", pack)
	name := filepath.Base(checkpoint)
	if isGGUF {
		name = strings.TrimSuffix(name, filepath.Ext(name))
	}
	if name != "" && name != "." {
		args = append(args, "--name", name)
	}
	if req.Mq8 && !isGGUF && qwen4TextTypes[checkpointModelType(checkpoint)] {
		args = append(args, "--dense-i8", "both", "--head-i8")
	}
	return args
}

func (s *AppService) HosoHosoBuild(req HosoHosoRequest) error {
	root, err := s.hosohosoRoot(req)
	if err != nil {
		return err
	}
	models := req.HosoHosoModels
	if models == "" {
		models = "all"
	}
	cmd := exec.Command("cmake", "-S", ".", "-B", "build-hoso", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CUDA_ARCHITECTURES=89", fmt.Sprintf("-DHOSOHOSO_MODELS=%s", models))
	cmd.Dir = root
	if err := s.run(cmd); err != nil {
		return err
	}
	buildCmd := exec.Command("cmake", "--build", "build-hoso", "-j8")
	buildCmd.Dir = root
	return s.run(buildCmd)
}

func (s *AppService) HosoHosoConvert(req HosoHosoRequest) error {
	root, err := s.hosohosoRoot(req)
	if err != nil {
		return err
	}
	checkpoint := strings.TrimSpace(req.Checkpoint)
	if checkpoint == "" {
		return errors.New("choose a checkpoint directory or GGUF file")
	}
	pack := s.hosohosoPack(req)
	pyScript := filepath.Join("tools", "convert", "convert.py")
	args := append([]string{pyScript}, convertArgs(req, checkpoint, pack)...)
	cmd, err := pythonCommand(root, nil, args...)
	if err != nil {
		return err
	}
	cmd.Dir = root
	return s.run(cmd)
}

func (s *AppService) hosohosoExe(req HosoHosoRequest, name string) (string, string, error) {
	root, err := s.hosohosoRoot(req)
	if err != nil {
		return "", "", err
	}
	exe := filepath.Join(root, "bin", name)
	if _, err := os.Stat(exe); err != nil {
		exeFallback := filepath.Join(root, "build-hoso", "bin", name)
		if _, err2 := os.Stat(exeFallback); err2 == nil {
			return root, exeFallback, nil
		}
		return root, exe, err
	}
	return root, exe, nil
}

func (s *AppService) HosoHosoServe(req HosoHosoRequest) error {
	root, exe, err := s.hosohosoExe(req, "hosohoso.exe")
	if err != nil {
		root, exe, err = s.hosohosoExe(req, "hosohoso")
		if err != nil {
			return err
		}
	}
	pack := s.hosohosoPack(req)
	cmd := exec.Command(exe, "serve", "--model", pack)
	cmd.Dir = root
	return s.run(cmd)
}

func (s *AppService) HosoHosoBench(req HosoHosoRequest) error {
	root, exe, err := s.hosohosoExe(req, "hosohoso-bench.exe")
	if err != nil {
		root, exe, err = s.hosohosoExe(req, "hosohoso-bench")
		if err != nil {
			return err
		}
	}
	pack := s.hosohosoPack(req)
	cmd := exec.Command(exe, "--model", pack)
	cmd.Dir = root
	return s.run(cmd)
}

func (s *AppService) DownloadHF(req HFDownloadRequest) error {
	if req.RepoID == "requirements" || req.RepoID == "deps" {
		uv, err := exec.LookPath("uv")
		if err != nil {
			return errors.New("uv not found on PATH: install uv to install Python requirements")
		}
		cmd := exec.Command(uv, "pip", "install", "-r", "requirements.txt", "huggingface_hub")
		return s.run(cmd)
	}

	if req.RepoID == "llama.cpp" || req.RepoID == "llamacpp" {
		os.MkdirAll(req.DestDir, 0755)
		releaseURL := "https://github.com/ggml-org/llama.cpp/releases/latest/download/llama-bin-win-cuda-12.4-x64.zip"
		if strings.Contains(strings.ToLower(req.Filename), "vulkan") {
			releaseURL = "https://github.com/ggml-org/llama.cpp/releases/latest/download/llama-bin-win-vulkan-x64.zip"
		}

		client := &http.Client{Timeout: 30 * time.Minute}
		resp, err := client.Get(releaseURL)
		if err != nil {
			return err
		}
		defer resp.Body.Close()

		tmpZip := filepath.Join(req.DestDir, "llama_release.zip")
		out, err := os.Create(tmpZip)
		if err != nil {
			return err
		}
		_, err = io.Copy(out, resp.Body)
		out.Close()
		if err != nil {
			return err
		}
		return nil
	}

	dest := req.DestDir
	if dest == "" {
		dest = "models"
	}
	os.MkdirAll(dest, 0755)

	pyCode := fmt.Sprintf(`
import sys
from huggingface_hub import hf_hub_download
path = hf_hub_download(repo_id="%s", filename="%s", local_dir="%s")
print("Saved to:", path)
`, req.RepoID, req.Filename, dest)

	cmd, err := pythonCommand(dest, nil, "-c", pyCode)
	if err != nil {
		return err
	}
	return s.run(cmd)
}

func (s *AppService) PickFile(kind string) (string, error) {
	cwd, _ := os.Getwd()
	return cwd, nil
}

func (s *AppService) PickDir() (string, error) {
	cwd, _ := os.Getwd()
	return cwd, nil
}

func (s *AppService) PickSave(kind string) (string, error) {
	cwd, _ := os.Getwd()
	return cwd, nil
}

func (s *AppService) GetVersion() string {
	return CurrentVersion
}

func (s *AppService) CheckUpdate() (*UpdateInfo, error) {
	return CheckForUpdate()
}

func (s *AppService) ApplyUpdate(downloadURL string) (string, error) {
	return DownloadAndInstallUpdate(downloadURL)
}
