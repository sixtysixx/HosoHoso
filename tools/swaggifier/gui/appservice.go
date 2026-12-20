package main

import (
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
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

type SwaggifierRequest struct {
	Backend      string `json:"backend"`
	SwaggifierDir    string `json:"swaggifierDir"`
	Checkpoint   string `json:"checkpoint"`
	SwaggifierModels string `json:"swaggifierModels"`
	PackOut      string `json:"packOut"`
	Mq8          bool   `json:"dq8"`
}

type HFDownloadRequest struct {
	RepoID   string `json:"repoId"`
	Filename string `json:"filename"`
	DestDir  string `json:"destDir"`
}

type AppService struct {
	cmd *exec.Cmd
}

type lineWriter struct {
	buf []byte
}

func emitLog(line string) {
	// Handled via standard stdout capture in run()
}

func emitDone(success bool, errStr string) {}

func (w *lineWriter) Write(p []byte) (int, error) {
	w.buf = append(w.buf, p...)
	for {
		idx := strings.IndexByte(string(w.buf), '\n')
		if idx < 0 {
			break
		}
		line := string(w.buf[:idx])
		w.buf = w.buf[idx+1:]
		// no-op event emitter
		_ = line
	}
	return len(p), nil
}

func (w *lineWriter) flush() {
	w.buf = nil
}

func (s *AppService) run(cmd *exec.Cmd) error {
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func (s *AppService) Stop() error {
	if s.cmd != nil && s.cmd.Process != nil {
		err := s.cmd.Process.Kill()
		s.cmd = nil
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
				filepath.Join("tools", "swaggifier", "compression", "auto_compress.py"),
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
	return "", errors.New("auto_compress.py not found in ancestor search (expected tools/swaggifier/compression/auto_compress.py)")
}

func (s *AppService) Compress(req CompressRequest) error {
	script, err := findAutoCompress()
	if err != nil {
		return err
	}
	out := req.Out
	if out == "" {
		modelBase := filepath.Base(strings.TrimRight(req.Model, "/"))
		out = strings.TrimSuffix(modelBase, ".gguf") + "-swaggified.gguf"
		if !filepath.IsAbs(out) && !strings.HasPrefix(out, "models") {
			out = filepath.Join("models", out)
		}
	}
	args, err := compressArgs(req, script, out)
	if err != nil {
		return err
	}
	cmd := exec.Command("uv", args...)
	cmd.Dir = filepath.Dir(script)
	return s.run(cmd)
}

func abliterateOutPath(out string) string {
	return strings.TrimSuffix(out, ".gguf") + ".abliterated.gguf"
}

func compressArgs(req CompressRequest, script, out string) ([]string, error) {
	var args []string
	args = append(args, "run", "python", script, "--model", req.Model, "--out", out, "--target-bpw", fmt.Sprintf("%f", req.TargetBpw))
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

func (s *AppService) swaggifierRoot(req SwaggifierRequest) (string, error) {
	if req.SwaggifierDir != "" {
		return filepath.Abs(req.SwaggifierDir)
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

func (s *AppService) swaggifierPack(req SwaggifierRequest) string {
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
	return filepath.Join("models", base+suffix+".swaggifier")
}

func (s *AppService) SwaggifierBuild(req SwaggifierRequest) error {
	root, err := s.swaggifierRoot(req)
	if err != nil {
		return err
	}
	models := req.SwaggifierModels
	if models == "" {
		models = "all"
	}
	cmd := exec.Command("cmake", "-S", ".", "-B", "build-ada", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CUDA_ARCHITECTURES=89", fmt.Sprintf("-DSWAGGIFIER_MODELS=%s", models))
	cmd.Dir = root
	if err := s.run(cmd); err != nil {
		return err
	}
	buildCmd := exec.Command("cmake", "--build", "build-ada", "-j8")
	buildCmd.Dir = root
	return s.run(buildCmd)
}

func (s *AppService) SwaggifierConvert(req SwaggifierRequest) error {
	root, err := s.swaggifierRoot(req)
	if err != nil {
		return err
	}
	pack := s.swaggifierPack(req)
	pyScript := filepath.Join("tools", "convert", "convert.py")
	args := []string{pyScript, "--model", req.Checkpoint, "--out", pack}
	if req.Mq8 {
		args = append(args, "--dq8")
	}
	cmd := exec.Command("uv", append([]string{"run", "python"}, args...)...)
	cmd.Dir = root
	return s.run(cmd)
}

func (s *AppService) swaggifierExe(req SwaggifierRequest, name string) (string, string, error) {
	root, err := s.swaggifierRoot(req)
	if err != nil {
		return "", "", err
	}
	exe := filepath.Join(root, "bin", name)
	if _, err := os.Stat(exe); err != nil {
		exeFallback := filepath.Join(root, "build-ada", "bin", name)
		if _, err2 := os.Stat(exeFallback); err2 == nil {
			return root, exeFallback, nil
		}
		return root, exe, err
	}
	return root, exe, nil
}

func (s *AppService) SwaggifierServe(req SwaggifierRequest) error {
	root, exe, err := s.swaggifierExe(req, "swaggifier.exe")
	if err != nil {
		root, exe, err = s.swaggifierExe(req, "swaggifier")
		if err != nil {
			return err
		}
	}
	pack := s.swaggifierPack(req)
	cmd := exec.Command(exe, "serve", "--model", pack)
	cmd.Dir = root
	return s.run(cmd)
}

func (s *AppService) SwaggifierBench(req SwaggifierRequest) error {
	root, exe, err := s.swaggifierExe(req, "swaggifier-bench.exe")
	if err != nil {
		root, exe, err = s.swaggifierExe(req, "swaggifier-bench")
		if err != nil {
			return err
		}
	}
	pack := s.swaggifierPack(req)
	cmd := exec.Command(exe, "--model", pack)
	cmd.Dir = root
	return s.run(cmd)
}

func (s *AppService) DownloadHF(req HFDownloadRequest) error {
	if req.RepoID == "requirements" || req.RepoID == "deps" {
		cmd := exec.Command("uv", "pip", "install", "-r", "requirements.txt", "huggingface_hub")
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

	cmd := exec.Command("uv", "run", "python", "-c", pyCode)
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
