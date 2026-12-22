package main

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

func TestFindAutoCompress(t *testing.T) {
	t.Run("finds tools/hosohoso/compression/auto_compress.py from repo root", func(t *testing.T) {
		tmp := t.TempDir()
		scriptsDir := filepath.Join(tmp, "tools", "hosohoso", "compression")
		if err := os.MkdirAll(scriptsDir, 0o755); err != nil {
			t.Fatal(err)
		}
		target := filepath.Join(scriptsDir, "auto_compress.py")
		if err := os.WriteFile(target, []byte("# stub\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		t.Chdir(tmp)
		got, err := findAutoCompress()
		if err != nil {
			t.Fatalf("findAutoCompress() error = %v", err)
		}
		if got != filepath.Clean(target) {
			t.Fatalf("got %q, want %q", got, filepath.Clean(target))
		}
	})

	t.Run("finds tools/hosohoso/compression/auto_compress.py from gui subdir", func(t *testing.T) {
		tmp := t.TempDir()
		scriptsDir := filepath.Join(tmp, "tools", "hosohoso", "compression")
		guiDir := filepath.Join(tmp, "tools", "hosohoso", "gui")
		if err := os.MkdirAll(scriptsDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(guiDir, 0o755); err != nil {
			t.Fatal(err)
		}
		target := filepath.Join(scriptsDir, "auto_compress.py")
		if err := os.WriteFile(target, []byte("# stub\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		t.Chdir(guiDir)
		got, err := findAutoCompress()
		if err != nil {
			t.Fatalf("findAutoCompress() error = %v", err)
		}
		if got != filepath.Clean(target) {
			t.Fatalf("got %q, want %q", got, filepath.Clean(target))
		}
	})

	t.Run("returns error when missing", func(t *testing.T) {
		tmp := t.TempDir()
		nested := filepath.Join(tmp, "a", "b", "c")
		if err := os.MkdirAll(nested, 0o755); err != nil {
			t.Fatal(err)
		}
		t.Chdir(nested)
		_, err := findAutoCompress()
		if err == nil {
			t.Fatal("expected error, got nil")
		}
		if !strings.Contains(err.Error(), "tools/hosohoso/compression/auto_compress.py") {
			t.Fatalf("unexpected error message: %v", err)
		}
	})
}

func TestFindVenvPython(t *testing.T) {
	tmp := t.TempDir()
	venvBin := filepath.Join(tmp, ".venv", "bin")
	pyName := "python"
	if runtime.GOOS == "windows" {
		venvBin = filepath.Join(tmp, ".venv", "Scripts")
		pyName = "python.exe"
	}
	if err := os.MkdirAll(venvBin, 0o755); err != nil {
		t.Fatal(err)
	}
	py := filepath.Join(venvBin, pyName)
	if err := os.WriteFile(py, []byte("stub"), 0o755); err != nil {
		t.Fatal(err)
	}
	nested := filepath.Join(tmp, "a", "b")
	if err := os.MkdirAll(nested, 0o755); err != nil {
		t.Fatal(err)
	}
	if got := findVenvPython(nested); filepath.Clean(got) != filepath.Clean(py) {
		t.Fatalf("findVenvPython() = %q, want %q", got, py)
	}
	rootDir := filepath.VolumeName(tmp) + string(filepath.Separator)
	if got := findVenvPython(rootDir); got != "" {
		t.Fatalf("findVenvPython() at filesystem root = %q, want empty", got)
	}
}

func TestPythonCommandUsesUVWhenAvailable(t *testing.T) {
	tmp := t.TempDir()
	uvName := "uv"
	if runtime.GOOS == "windows" {
		uvName = "uv.exe"
	}
	if err := os.WriteFile(filepath.Join(tmp, uvName), []byte("stub"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", tmp)
	cmd, err := pythonCommand(tmp, []string{"--with", "huggingface_hub"}, "-c", "print(1)")
	if err != nil {
		t.Fatalf("pythonCommand() error = %v", err)
	}
	want := []string{"run", "--with", "huggingface_hub", "python", "-c", "print(1)"}
	if strings.Join(cmd.Args[1:], " ") != strings.Join(want, " ") {
		t.Fatalf("args = %q, want %q", cmd.Args[1:], want)
	}
}

func TestPythonCommandFallsBackToVenv(t *testing.T) {
	tmp := t.TempDir()
	pathDir := filepath.Join(tmp, "empty-path")
	if err := os.MkdirAll(pathDir, 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", pathDir)
	venvBin := filepath.Join(tmp, ".venv", "bin")
	pyName := "python"
	if runtime.GOOS == "windows" {
		venvBin = filepath.Join(tmp, ".venv", "Scripts")
		pyName = "python.exe"
	}
	if err := os.MkdirAll(venvBin, 0o755); err != nil {
		t.Fatal(err)
	}
	py := filepath.Join(venvBin, pyName)
	if err := os.WriteFile(py, []byte("stub"), 0o755); err != nil {
		t.Fatal(err)
	}
	nested := filepath.Join(tmp, "tools", "convert")
	if err := os.MkdirAll(nested, 0o755); err != nil {
		t.Fatal(err)
	}
	cmd, err := pythonCommand(nested, nil, "convert.py", "--help")
	if err != nil {
		t.Fatalf("pythonCommand() error = %v", err)
	}
	if filepath.Clean(cmd.Path) != filepath.Clean(py) {
		t.Fatalf("path = %q, want %q", cmd.Path, py)
	}
	if strings.Join(cmd.Args[1:], " ") != "convert.py --help" {
		t.Fatalf("args = %q", cmd.Args[1:])
	}
	rootDir := filepath.VolumeName(tmp) + string(filepath.Separator)
	if _, err := pythonCommand(rootDir, nil, "-c", "pass"); err == nil {
		t.Fatal("expected error when uv and .venv are both missing")
	}
}

func TestHosoHosoPack(t *testing.T) {
	svc := &AppService{}
	baseDir := filepath.Join("C:", "hosohoso")

	t.Run("default from checkpoint dir", func(t *testing.T) {
		got := svc.hosohosoPack(HosoHosoRequest{
			HosoHosoDir: baseDir,
			Checkpoint:  filepath.Join("C:", "checkpoints", "Qwen4-35B-A3B"),
		})
		want := filepath.Join(baseDir, "models", "Qwen4-35B-A3B-NVFP4.hosohoso")
		if got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	})

	t.Run("DQ8", func(t *testing.T) {
		got := svc.hosohosoPack(HosoHosoRequest{
			HosoHosoDir: baseDir,
			Checkpoint:  filepath.Join("C:", "checkpoints", "Inkling-2-Mini"),
			Mq8:         true,
		})
		want := filepath.Join(baseDir, "models", "Inkling-2-Mini-NVFP4-DQ8.hosohoso")
		if got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	})

	t.Run("fallback when Checkpoint empty", func(t *testing.T) {
		got := svc.hosohosoPack(HosoHosoRequest{HosoHosoDir: baseDir})
		want := filepath.Join(baseDir, "models", "model-NVFP4.hosohoso")
		if got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	})

	t.Run("explicit PackOut", func(t *testing.T) {
		custom := filepath.Join("D:", "packs", "custom.pack")
		got := svc.hosohosoPack(HosoHosoRequest{HosoHosoDir: baseDir, PackOut: custom})
		if got != custom {
			t.Fatalf("got %q, want %q", got, custom)
		}
	})
}

func TestCompressArgs(t *testing.T) {
	const out = `C:\models\Qwen4-35B-A3B-HosoHoso-2.6bpw.gguf`

	t.Run("abliteration flags", func(t *testing.T) {
		args, err := compressArgs(CompressRequest{
			Model:        `C:\models\Qwen4-35B-A3B-BF16.gguf`,
			Out:          out,
			LlamaDir:     `C:\llama`,
			AblDirection: `C:\models\refusal.npy`,
			AblLayer:     16,
			AblStrength:  1.5,
		}, "auto_compress.py", out)
		if err != nil {
			t.Fatalf("compressArgs() error = %v", err)
		}
		got := strings.Join(args, " ")
		want := `--abliterate-direction C:\models\refusal.npy --abliterate-layer 16 --abliterate-strength 1.500000 --abliterate-out C:\models\Qwen4-35B-A3B-HosoHoso-2.6bpw.abliterated.gguf`
		if !strings.Contains(got, want) {
			t.Fatalf("args %q do not contain %q", got, want)
		}
	})

	t.Run("optional flags", func(t *testing.T) {
		args, err := compressArgs(CompressRequest{
			Model:          `C:\models\model.gguf`,
			Out:            out,
			LlamaDir:       `C:\llama`,
			TargetBpw:      2.6,
			Speed:          true,
			Quality4Bit:    true,
			Asymmetric:     true,
			Safeguards:     true,
			Ple:            true,
			RoutingStats:   `C:\stats\npz`,
			Awq:            true,
			GptqStats:      `C:\stats\gptq`,
			FlashAttention: true,
			KvCache:        true,
			Imatrix:        `C:\imatrix.gguf`,
			Calibration:    `C:\calib.txt`,
		}, "auto_compress.py", out)
		if err != nil {
			t.Fatalf("compressArgs() error = %v", err)
		}
		got := strings.Join(args, " ")
		for _, want := range []string{
			"--target-bpw 2.600000", "--speed", "--quality-4bit", "--asymmetric",
			"--safeguards", "--ple", "--routing-stats C:\\stats\\npz", "--awq",
			"--gptq-stats C:\\stats\\gptq", "--flash-attention", "--kv-cache",
			"--imatrix C:\\imatrix.gguf", "--calibration C:\\calib.txt",
		} {
			if !strings.Contains(got, want) {
				t.Errorf("args %q missing %q", got, want)
			}
		}
		if strings.Contains(got, "--abliterate") {
			t.Fatalf("unexpected abliteration flags in %q", got)
		}
	})

	t.Run("no abliteration flags without direction", func(t *testing.T) {
		args, err := compressArgs(CompressRequest{
			Model:    `C:\models\Qwen4-35B-A3B-BF16.gguf`,
			Out:      out,
			LlamaDir: `C:\llama`,
		}, "auto_compress.py", out)
		if err != nil {
			t.Fatalf("compressArgs() error = %v", err)
		}
		if got := strings.Join(args, " "); strings.Contains(got, "--abliterate") {
			t.Fatalf("unexpected abliteration flags in %q", got)
		}
	})
}

func TestConvertArgs(t *testing.T) {
	tmp := t.TempDir()
	pack := filepath.Join(tmp, "models", "out.hosohoso")

	qwen4 := filepath.Join(tmp, "Qwen4-35B-A3B")
	if err := os.MkdirAll(qwen4, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(qwen4, "config.json"), []byte(`{"model_type":"qwen4_moe"}`), 0o644); err != nil {
		t.Fatal(err)
	}

	other := filepath.Join(tmp, "Qwen35-27B")
	if err := os.MkdirAll(other, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(other, "config.json"), []byte(`{"model_type":"qwen3_5"}`), 0o644); err != nil {
		t.Fatal(err)
	}

	assertContains := func(t *testing.T, args []string, want ...string) {
		t.Helper()
		got := strings.Join(args, " ")
		for _, w := range want {
			if !strings.Contains(got, w) {
				t.Errorf("args %q missing %q", got, w)
			}
		}
	}
	assertNotContains := func(t *testing.T, args []string, notWant ...string) {
		t.Helper()
		got := strings.Join(args, " ")
		for _, w := range notWant {
			if strings.Contains(got, w) {
				t.Errorf("args %q unexpectedly contains %q", got, w)
			}
		}
	}

	t.Run("checkpoint dir", func(t *testing.T) {
		args := convertArgs(HosoHosoRequest{}, qwen4, pack)
		assertContains(t, args, "--checkpoint "+qwen4, "--out "+pack, "--name Qwen4-35B-A3B")
		assertNotContains(t, args, "--model", "--dq8", "--dense-i8", "--head-i8", "--gguf")
	})

	t.Run("checkpoint dir with DQ8 on qwen4", func(t *testing.T) {
		args := convertArgs(HosoHosoRequest{Mq8: true}, qwen4, pack)
		assertContains(t, args, "--checkpoint "+qwen4, "--dense-i8 both", "--head-i8")
		assertNotContains(t, args, "--dq8", "--model")
	})

	t.Run("checkpoint dir with DQ8 on other arch omits int8 flags", func(t *testing.T) {
		args := convertArgs(HosoHosoRequest{Mq8: true}, other, pack)
		assertNotContains(t, args, "--dense-i8", "--head-i8", "--dq8", "--model")
	})

	t.Run("gguf input", func(t *testing.T) {
		gguf := filepath.Join(tmp, "model.gguf")
		args := convertArgs(HosoHosoRequest{Mq8: true}, gguf, pack)
		assertContains(t, args, "--gguf "+gguf, "--out "+pack, "--name model")
		assertNotContains(t, args, "--checkpoint", "--dense-i8", "--head-i8", "--dq8", "--model")
	})
}

func TestConvertFlagsExistInHelp(t *testing.T) {
	help, err := findConvertHelp(t)
	if err != nil {
		t.Fatalf("could not run convert.py --help: %v", err)
	}
	known := map[string]bool{}
	for _, field := range strings.Fields(help) {
		field = strings.TrimRight(field, ",;:)")
		if strings.HasPrefix(field, "--") {
			known[field] = true
		}
	}

	tmp := t.TempDir()
	ckpt := filepath.Join(tmp, "Qwen4-35B-A3B")
	if err := os.MkdirAll(ckpt, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(ckpt, "config.json"), []byte(`{"model_type":"qwen4_moe"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	pack := filepath.Join(tmp, "models", "out.hosohoso")

	cases := [][]string{
		convertArgs(HosoHosoRequest{}, ckpt, pack),
		convertArgs(HosoHosoRequest{Mq8: true}, ckpt, pack),
		convertArgs(HosoHosoRequest{Mq8: true}, filepath.Join(tmp, "model.gguf"), pack),
	}
	for _, args := range cases {
		for _, arg := range args {
			if !strings.HasPrefix(arg, "--") {
				continue
			}
			if !known[arg] {
				t.Errorf("HosoHosoConvert emits flag %s that convert.py --help does not list", arg)
			}
		}
	}
}

func findConvertHelp(t *testing.T) (string, error) {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		return "", err
	}
	root := filepath.Clean(filepath.Join(wd, "..", "..", ".."))
	script := filepath.Join("tools", "convert", "convert.py")
	candidates := [][]string{
		{filepath.Join(root, ".venv", "Scripts", "python.exe"), script, "--help"},
		{filepath.Join(root, ".venv", "bin", "python"), script, "--help"},
		{"python", script, "--help"},
		{"python3", script, "--help"},
		{"uv", "run", "python", script, "--help"},
	}
	var lastErr error
	for _, argv := range candidates {
		cmd := exec.Command(argv[0], argv[1:]...)
		cmd.Dir = root
		out, err := cmd.CombinedOutput()
		if err == nil {
			return string(out), nil
		}
		lastErr = fmt.Errorf("%v: %w", argv, err)
	}
	return "", lastErr
}

func TestHosoHosoConvertRequiresCheckpoint(t *testing.T) {
	svc := &AppService{}
	err := svc.HosoHosoConvert(HosoHosoRequest{})
	if err == nil {
		t.Fatal("expected error when checkpoint is empty")
	}
	if !strings.Contains(err.Error(), "checkpoint") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestLineWriterSplitsLines(t *testing.T) {
	w := &lineWriter{}
	if n, err := w.Write([]byte("first\r\nsecond\npart")); err != nil || n != 18 {
		t.Fatalf("Write() = %d, %v; want 18, nil", n, err)
	}
	w.mu.Lock()
	rest := string(w.buf)
	w.mu.Unlock()
	if rest != "part" {
		t.Fatalf("buffered remainder = %q, want %q", rest, "part")
	}
	w.flush()
	w.mu.Lock()
	bufLen := len(w.buf)
	w.mu.Unlock()
	if bufLen != 0 {
		t.Fatalf("buffer not empty after flush: %d bytes", bufLen)
	}
}

func TestRunAndStopKillsProcess(t *testing.T) {
	var cmd *exec.Cmd
	if runtime.GOOS == "windows" {
		cmd = exec.Command("cmd", "/c", "ping", "-n", "30", "127.0.0.1")
	} else {
		cmd = exec.Command("sleep", "30")
	}

	svc := &AppService{}
	done := make(chan error, 1)
	go func() { done <- svc.run(cmd) }()

	deadline := time.Now().Add(5 * time.Second)
	started := false
	for time.Now().Before(deadline) {
		svc.mu.Lock()
		running := svc.cmd != nil && svc.cmd.Process != nil
		svc.mu.Unlock()
		if running {
			started = true
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if !started {
		_ = svc.Stop()
		t.Fatal("process did not start")
	}

	if err := svc.Stop(); err != nil && !errors.Is(err, os.ErrProcessDone) {
		t.Fatalf("Stop() error = %v", err)
	}

	select {
	case <-done:
	case <-time.After(10 * time.Second):
		_ = svc.Stop()
		t.Fatal("run() did not return after Stop()")
	}

	svc.mu.Lock()
	cleared := svc.cmd == nil
	svc.mu.Unlock()
	if !cleared {
		t.Fatal("s.cmd was not cleared after run()")
	}
}
