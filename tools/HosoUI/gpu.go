package main

import (
	"bytes"
	"fmt"
	"os/exec"
	"strings"
)

type GPUInfo struct {
	Name        string `json:"name"`
	VRAMTotalMB int    `json:"vramTotalMb"`
	Recommended string `json:"recommended"`
}

// DetectGPU detects primary NVIDIA GPU using nvidia-smi.
func (s *AppService) DetectGPU() GPUInfo {
	info := GPUInfo{Name: "CPU / Standard Device", VRAMTotalMB: 0, Recommended: "Balanced Preset"}
	cmd := exec.Command("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits")
	var out bytes.Buffer
	cmd.Stdout = &out
	if err := cmd.Run(); err == nil {
		line := strings.TrimSpace(out.String())
		if line != "" {
			parts := strings.Split(line, ",")
			info.Name = strings.TrimSpace(parts[0])
			if len(parts) > 1 {
				var vram int
				if _, err := fmt.Sscanf(strings.TrimSpace(parts[1]), "%d", &vram); err == nil {
					info.VRAMTotalMB = vram
					if vram >= 20000 {
						info.Recommended = "Speed / Ada Preset (2.6 bpw)"
					} else if vram >= 12000 {
						info.Recommended = "Balanced 4-bit Preset"
					} else {
						info.Recommended = "High Compression (IQ1_S)"
					}
				}
			}
		}
	}
	return info
}
