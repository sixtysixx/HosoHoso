package main

import (
	"archive/zip"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path"
	"path/filepath"
	"strings"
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
		{"hosohoso-v0.3.1", "v0.3.0", true},
		{"hosohoso-v0.3.0", "hosohoso-v0.3.0", false},
		{"hosohoso-v0.3.0-rc1", "hosohoso-v0.3.0", false},
		{"hosohoso-v0.3.0", "hosohoso-v0.3.0-rc1", true},
	}

	for _, tt := range tests {
		got := isNewerVersion(tt.latest, tt.current)
		if got != tt.newer {
			t.Errorf("isNewerVersion(%q, %q) = %v; want %v", tt.latest, tt.current, got, tt.newer)
		}
	}
}

func TestParseSemverPrefix(t *testing.T) {
	nums, pre := parseSemver("hosohoso-v0.3.1")
	if len(nums) != 3 || nums[0] != 0 || nums[1] != 3 || nums[2] != 1 || pre != "" {
		t.Fatalf("parseSemver(hosohoso-v0.3.1) = %v, %q", nums, pre)
	}
	nums, pre = parseSemver("hosohoso-v0.4.0-rc2")
	if len(nums) != 3 || nums[0] != 0 || nums[1] != 4 || nums[2] != 0 || pre != "rc2" {
		t.Fatalf("parseSemver(hosohoso-v0.4.0-rc2) = %v, %q", nums, pre)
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
			if ua := r.Header.Get("User-Agent"); ua != "hosohoso-updater/"+CurrentVersion {
				t.Errorf("unexpected User-Agent: %s", ua)
			}
			rel := githubRelease{
				TagName:     "v0.3.1",
				Name:        "Release 0.3.1",
				Body:        "Fixes and improvements",
				PublishedAt: "2026-12-16T12:00:00Z",
				Assets: []githubAsset{
					{
						Name:               "hosohoso-windows-amd64.zip",
						BrowserDownloadURL: "https://example.com/hosohoso-windows-amd64.zip",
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
		if info.DownloadURL != "https://example.com/hosohoso-windows-amd64.zip" {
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
						Name:               "hosohoso-windows-amd64.zip",
						BrowserDownloadURL: "https://example.com/hosohoso-windows-amd64.zip",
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

	f2, err := zw.Create("hosohoso.exe")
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
	if err := extractZipEntry(zipPath, "hosohoso.exe", dstExe); err != nil {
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

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func testZipBytes(t *testing.T, payload string) []byte {
	t.Helper()
	buf := new(bytes.Buffer)
	zw := zip.NewWriter(buf)
	w, err := zw.Create("hosohoso.exe")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write([]byte(payload)); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func newUpdateTestServer(t *testing.T, zipBytes []byte, sumsBody string) *httptest.Server {
	t.Helper()
	ts := httptest.NewServer(http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
		switch path.Base(r.URL.Path) {
		case "SHA256SUMS.txt":
			rw.Header().Set("Content-Type", "text/plain")
			rw.Write([]byte(sumsBody))
		case "hosohoso-windows-amd64.zip":
			rw.Header().Set("Content-Type", "application/zip")
			rw.Write(zipBytes)
		default:
			http.NotFound(rw, r)
		}
	}))
	t.Cleanup(ts.Close)
	return ts
}

func useTestUpdatePrefix(t *testing.T, prefix string) {
	t.Helper()
	orig := updateDownloadPrefix
	updateDownloadPrefix = prefix
	t.Cleanup(func() { updateDownloadPrefix = orig })
}

func TestUpdateDownloadRejectsUntrustedURL(t *testing.T) {
	for _, url := range []string{
		"https://example.com/hosohoso-windows-amd64.zip",
		"http://github.com/sixtysixx/hosohoso/releases/download/v0.3.1/hosohoso-windows-amd64.zip",
		"https://github.com/evil/hosohoso/releases/download/v0.3.1/hosohoso-windows-amd64.zip",
	} {
		if _, err := DownloadAndInstallUpdate(url); err == nil {
			t.Errorf("expected %q to be rejected", url)
		} else if !strings.Contains(err.Error(), "untrusted URL") {
			t.Errorf("unexpected error for %q: %v", url, err)
		}
	}
}

func TestDownloadAndInstallUpdate(t *testing.T) {
	zipBytes := testZipBytes(t, "new binary payload")
	sums := fmt.Sprintf("%s  hosohoso-windows-amd64.zip\n", sha256Hex(zipBytes))
	ts := newUpdateTestServer(t, zipBytes, sums)
	useTestUpdatePrefix(t, ts.URL+"/releases/")

	downloadURL := ts.URL + "/releases/hosohoso-windows-amd64.zip"
	status, err := DownloadAndInstallUpdate(downloadURL)
	if err != nil {
		t.Fatalf("DownloadAndInstallUpdate failed: %v", err)
	}

	if status == "" {
		t.Errorf("expected non-empty status string")
	}
}

func TestUpdateChecksumMismatch(t *testing.T) {
	zipBytes := testZipBytes(t, "new binary payload")
	wrong := strings.Repeat("0", 64)
	sums := fmt.Sprintf("%s  hosohoso-windows-amd64.zip\n", wrong)
	ts := newUpdateTestServer(t, zipBytes, sums)
	useTestUpdatePrefix(t, ts.URL+"/releases/")

	_, err := DownloadAndInstallUpdate(ts.URL + "/releases/hosohoso-windows-amd64.zip")
	if err == nil {
		t.Fatal("expected checksum mismatch error")
	}
	if !strings.Contains(err.Error(), "checksum mismatch") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestUpdateChecksumMissingEntry(t *testing.T) {
	zipBytes := testZipBytes(t, "new binary payload")
	sums := fmt.Sprintf("%s  hosohoso-linux-amd64.zip\n", sha256Hex(zipBytes))
	ts := newUpdateTestServer(t, zipBytes, sums)
	useTestUpdatePrefix(t, ts.URL+"/releases/")

	_, err := DownloadAndInstallUpdate(ts.URL + "/releases/hosohoso-windows-amd64.zip")
	if err == nil {
		t.Fatal("expected missing checksum entry error")
	}
	if !strings.Contains(err.Error(), "no checksum entry") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestUpdateChecksumFileUnavailable(t *testing.T) {
	// The zip downloads, but SHA256SUMS.txt returns 404.
	zipBytes := testZipBytes(t, "new binary payload")
	ts := httptest.NewServer(http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
		if path.Base(r.URL.Path) == "hosohoso-windows-amd64.zip" {
			rw.Write(zipBytes)
			return
		}
		http.NotFound(rw, r)
	}))
	t.Cleanup(ts.Close)
	useTestUpdatePrefix(t, ts.URL+"/releases/")

	_, err := DownloadAndInstallUpdate(ts.URL + "/releases/hosohoso-windows-amd64.zip")
	if err == nil {
		t.Fatal("expected checksum download error")
	}
	if !strings.Contains(err.Error(), "checksum") {
		t.Fatalf("unexpected error: %v", err)
	}
}
