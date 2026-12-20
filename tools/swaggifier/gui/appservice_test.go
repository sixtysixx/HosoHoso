package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestFindAutoCompress(t *testing.T) {
	t.Run("finds tools/swaggifier/compression/auto_compress.py from repo root", func(t *testing.T) {
		tmp := t.TempDir()
		scriptsDir := filepath.Join(tmp, "tools", "swaggifier", "compression")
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

	t.Run("finds tools/swaggifier/compression/auto_compress.py from gui subdir", func(t *testing.T) {
		tmp := t.TempDir()
		scriptsDir := filepath.Join(tmp, "tools", "swaggifier", "compression")
		guiDir := filepath.Join(tmp, "tools", "swaggifier", "gui")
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
		if !strings.Contains(err.Error(), "tools/swaggifier/compression/auto_compress.py") {
			t.Fatalf("unexpected error message: %v", err)
		}
	})
}

func TestSwaggifierPack(t *testing.T) {
	svc := &AppService{}
	baseDir := filepath.Join("C:", "swaggifier")

	t.Run("default from checkpoint dir", func(t *testing.T) {
		got := svc.swaggifierPack(SwaggifierRequest{
			SwaggifierDir:     baseDir,
			CheckpointDir: filepath.Join("C:", "checkpoints", "Qwen4-35B-A3B"),
		})
		want := filepath.Join(baseDir, "models", "Qwen4-35B-A3B-NVFP4.swaggifier")
		if got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	})

	t.Run("DQ8", func(t *testing.T) {
		got := svc.swaggifierPack(SwaggifierRequest{
			SwaggifierDir:     baseDir,
			CheckpointDir: filepath.Join("C:", "checkpoints", "Inkling-2-Mini"),
			DQ8:           true,
		})
		want := filepath.Join(baseDir, "models", "Inkling-2-Mini-NVFP4-DQ8.swaggifier")
		if got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	})

	t.Run("fallback when CheckpointDir empty", func(t *testing.T) {
		got := svc.swaggifierPack(SwaggifierRequest{SwaggifierDir: baseDir})
		want := filepath.Join(baseDir, "models", "model-NVFP4.swaggifier")
		if got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	})

	t.Run("explicit PackOut", func(t *testing.T) {
		custom := filepath.Join("D:", "packs", "custom.pack")
		got := svc.swaggifierPack(SwaggifierRequest{SwaggifierDir: baseDir, PackOut: custom})
		if got != custom {
			t.Fatalf("got %q, want %q", got, custom)
		}
	})
}

func TestCompressValidation(t *testing.T) {
	tmp := t.TempDir()
	scriptsDir := filepath.Join(tmp, "tools", "swaggifier", "compression")
	if err := os.MkdirAll(scriptsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(scriptsDir, "auto_compress.py"), []byte("# stub\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Chdir(tmp)

	svc := &AppService{}

	t.Run("empty model", func(t *testing.T) {
		err := svc.Compress(CompressRequest{})
		if err == nil || !strings.Contains(err.Error(), "choose a source GGUF model") {
			t.Fatalf("unexpected error: %v", err)
		}
	})

	t.Run("missing model file", func(t *testing.T) {
		err := svc.Compress(CompressRequest{Model: filepath.Join(tmp, "missing.gguf")})
		if err == nil || !strings.Contains(err.Error(), "source model not found") {
			t.Fatalf("unexpected error: %v", err)
		}
	})

	t.Run("missing llama dir", func(t *testing.T) {
		modelPath := filepath.Join(tmp, "model.gguf")
		if err := os.WriteFile(modelPath, []byte("gguf"), 0o644); err != nil {
			t.Fatal(err)
		}
		err := svc.Compress(CompressRequest{Model: modelPath})
		if err == nil || !strings.Contains(err.Error(), "choose the llama.cpp directory") {
			t.Fatalf("unexpected error: %v", err)
		}
	})

	t.Run("non-numeric TargetBPW", func(t *testing.T) {
		modelPath := filepath.Join(tmp, "model.gguf")
		if err := os.WriteFile(modelPath, []byte("gguf"), 0o644); err != nil {
			t.Fatal(err)
		}
		llamaDir := filepath.Join(tmp, "llama")
		if err := os.MkdirAll(llamaDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(llamaDir, "llama-quantize.exe"), []byte("exe"), 0o644); err != nil {
			t.Fatal(err)
		}

		err := svc.Compress(CompressRequest{
			Model:     modelPath,
			LlamaDir:  llamaDir,
			TargetBPW: "not-a-number",
		})
		if err == nil {
			t.Fatal("expected error for non-numeric TargetBPW, got nil")
		}
	})
}

func TestCompressArgs(t *testing.T) {
	const out = `C:\models\Qwen4-35B-A3B-Swaggifier-2.6bpw.gguf`

	t.Run("abliteration flags use defaults", func(t *testing.T) {
		args, err := compressArgs(CompressRequest{
			Model:               `C:\models\Qwen4-35B-A3B-BF16.gguf`,
			Out:                 out,
			LlamaDir:            `C:\llama`,
			AbliterateDirection: `C:\models\refusal.npy`,
		}, "auto_compress.py", out)
		if err != nil {
			t.Fatalf("compressArgs() error = %v", err)
		}
		got := strings.Join(args, " ")
		want := `--abliterate-direction C:\models\refusal.npy --abliterate-out C:\models\Qwen4-35B-A3B-Swaggifier-2.6bpw.abliterated.gguf --abliterate-layer 16 --abliterate-strength 1.5`
		if !strings.Contains(got, want) {
			t.Fatalf("args %q do not contain %q", got, want)
		}
	})

	t.Run("abliteration flags honor explicit layer and strength", func(t *testing.T) {
		args, err := compressArgs(CompressRequest{
			Model:               `C:\models\Qwen4-35B-A3B-BF16.gguf`,
			Out:                 out,
			LlamaDir:            `C:\llama`,
			AbliterateDirection: `C:\models\refusal.npz`,
			AbliterateLayer:     "20",
			AbliterateStrength:  "0.8",
		}, "auto_compress.py", out)
		if err != nil {
			t.Fatalf("compressArgs() error = %v", err)
		}
		got := strings.Join(args, " ")
		if !strings.Contains(got, "--abliterate-layer 20 --abliterate-strength 0.8") {
			t.Fatalf("args %q missing explicit abliteration values", got)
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
