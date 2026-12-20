package main

import (
	"archive/zip"
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

func TestSemverComparison(t *testing.T) {
	tests := []struct {
		latest  string
		current string
		newer   bool
	}{
		{"v0.3.1", "v0.3.0", true},
		{"0.3.1", "v0.3.0", true},
		{"v0.4.0", "v0.3.5", true},
		{"v1.0.0", "v0.9.9", true},
		{"v0.3.0", "v0.3.0", false},
		{"v0.2.9", "v0.3.0", false},
		{"v0.3.0-rc1", "v0.3.0", false},
		{"v0.3.0", "v0.3.0-rc1", true},
		{"swaggifier-v0.3.1", "v0.3.0", true},
		{"swaggifier-v0.3.0", "swaggifier-v0.3.0", false},
		{"swaggifier-v0.3.0-rc1", "swaggifier-v0.3.0", false},
		{"swaggifier-v0.3.0", "swaggifier-v0.3.0-rc1", true},
	}

	for _, tt := range tests {
		got := isNewerVersion(tt.latest, tt.current)
		if got != tt.newer {
			t.Errorf("isNewerVersion(%q, %q) = %v; want %v", tt.latest, tt.current, got, tt.newer)
		}
	}
}

func TestParseSemverPrefix(t *testing.T) {
	nums, pre := parseSemver("swaggifier-v0.3.1")
	if len(nums) != 3 || nums[0] != 0 || nums[1] != 3 || nums[2] != 1 || pre != "" {
		t.Fatalf("parseSemver(swaggifier-v0.3.1) = %v, %q", nums, pre)
	}
	nums, pre = parseSemver("swaggifier-v0.4.0-rc2")
	if len(nums) != 3 || nums[0] != 0 || nums[1] != 4 || nums[2] != 0 || pre != "rc2" {
		t.Fatalf("parseSemver(swaggifier-v0.4.0-rc2) = %v, %q", nums, pre)
	}
}

func TestCheckForUpdate(t *testing.T) {
	origBase := apiBaseURL
	defer func() { apiBaseURL = origBase }()

	t.Run("newer version available", func(t *testing.T) {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != fmt.Sprintf("/repos/%s/%s/releases/latest", RepoOwner, RepoName) {
				http.NotFound(w, r)
				return
			}
			if ua := r.Header.Get("User-Agent"); ua != "swaggifier-updater/"+CurrentVersion {
				t.Errorf("unexpected User-Agent: %s", ua)
			}
			rel := githubRelease{
				TagName:     "v0.3.1",
				Name:        "Release 0.3.1",
				Body:        "Fixes and improvements",
				PublishedAt: "2026-12-16T12:00:00Z",
				Assets: []githubAsset{
					{
						Name:               "swaggifier-windows-amd64.zip",
						BrowserDownloadURL: "https://example.com/swaggifier-windows-amd64.zip",
					},
				},
			}
			json.NewEncoder(w).Encode(rel)
		}))
		defer ts.Close()

		apiBaseURL = ts.URL

		info, err := CheckForUpdate()
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !info.Available {
			t.Errorf("expected Available to be true")
		}
		if info.LatestVersion != "v0.3.1" {
			t.Errorf("expected LatestVersion v0.3.1, got %s", info.LatestVersion)
		}
		if info.DownloadURL != "https://example.com/swaggifier-windows-amd64.zip" {
			t.Errorf("unexpected DownloadURL: %s", info.DownloadURL)
		}
		if info.CurrentVersion != CurrentVersion {
			t.Errorf("expected CurrentVersion %s, got %s", CurrentVersion, info.CurrentVersion)
		}
		if info.ReleaseNotes != "Fixes and improvements" {
			t.Errorf("expected ReleaseNotes 'Fixes and improvements', got %s", info.ReleaseNotes)
		}
		if info.PublishedAt != "2026-12-16T12:00:00Z" {
			t.Errorf("expected PublishedAt '2026-12-16T12:00:00Z', got %s", info.PublishedAt)
		}
	})

	t.Run("same version not available", func(t *testing.T) {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			rel := githubRelease{
				TagName:     CurrentVersion,
				Body:        "Current release",
				PublishedAt: "2026-12-16T12:00:00Z",
				Assets: []githubAsset{
					{
						Name:               "swaggifier-windows-amd64.zip",
						BrowserDownloadURL: "https://example.com/swaggifier-windows-amd64.zip",
					},
				},
			}
			json.NewEncoder(w).Encode(rel)
		}))
		defer ts.Close()

		apiBaseURL = ts.URL

		info, err := CheckForUpdate()
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if info.Available {
			t.Errorf("expected Available to be false for identical version")
		}
	})
}

func TestExtractZipEntry(t *testing.T) {
	tmpDir := t.TempDir()
	zipPath := filepath.Join(tmpDir, "test.zip")

	// Create test zip with dummy files
	buf := new(bytes.Buffer)
	zw := zip.NewWriter(buf)

	f1, err := zw.Create("readme.txt")
	if err != nil {
		t.Fatal(err)
	}
	f1.Write([]byte("docs"))

	f2, err := zw.Create("swaggifier.exe")
	if err != nil {
		t.Fatal(err)
	}
	f2.Write([]byte("mock binary content"))

	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}

	if err := os.WriteFile(zipPath, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}

	dstExe := filepath.Join(tmpDir, "extracted.exe")
	if err := extractZipEntry(zipPath, "swaggifier.exe", dstExe); err != nil {
		t.Fatalf("extractZipEntry failed: %v", err)
	}

	content, err := os.ReadFile(dstExe)
	if err != nil {
		t.Fatal(err)
	}
	if string(content) != "mock binary content" {
		t.Errorf("unexpected content: %s", string(content))
	}
}

func TestDownloadAndInstallUpdate(t *testing.T) {
	// Create a zip with swaggifier.exe
	buf := new(bytes.Buffer)
	zw := zip.NewWriter(buf)
	w, err := zw.Create("swaggifier.exe")
	if err != nil {
		t.Fatal(err)
	}
	w.Write([]byte("new binary payload"))
	zw.Close()
	zipBytes := buf.Bytes()

	ts := httptest.NewServer(http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
		rw.Header().Set("Content-Type", "application/zip")
		rw.Write(zipBytes)
	}))
	defer ts.Close()

	// Download URL ending with .zip
	downloadURL := ts.URL + "/swaggifier-windows-amd64.zip"

	status, err := DownloadAndInstallUpdate(downloadURL)
	if err != nil {
		t.Fatalf("DownloadAndInstallUpdate failed: %v", err)
	}

	if status == "" {
		t.Errorf("expected non-empty status string")
	}
}
