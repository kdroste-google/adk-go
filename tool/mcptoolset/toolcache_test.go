// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package mcptoolset

import (
	"strconv"
	"testing"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

func TestNewToolListCacheZeroTTLCachesNothing(t *testing.T) {
	c := newToolListCache(0)
	if c != nil {
		t.Fatalf("newToolListCache(0) = %v, want nil", c)
	}
	c.clear() // a nil cache must be safe to clear
}

func TestToolListCacheGetPut(t *testing.T) {
	c := newToolListCache(time.Hour)
	if _, ok := c.get("a"); ok {
		t.Fatal("get on an empty cache hit")
	}
	tools := []*mcp.Tool{{Name: "x"}}
	c.put("a", tools)
	got, ok := c.get("a")
	if !ok || len(got) != 1 || got[0].Name != "x" {
		t.Fatalf("get(a) = %v, %v; want [x], true", got, ok)
	}
	// The cached slice is the cache's own: changing what was put or what was
	// got does not change the entry.
	tools[0] = &mcp.Tool{Name: "changed"}
	got[0] = &mcp.Tool{Name: "changed"}
	if again, _ := c.get("a"); again[0].Name != "x" {
		t.Errorf("entry changed through a returned or stored slice: %v", again[0].Name)
	}
	if _, ok := c.get("b"); ok {
		t.Error("get(b) hit an entry stored under a")
	}
}

func TestToolListCacheExpiredEntryMisses(t *testing.T) {
	c := newToolListCache(time.Hour)
	c.put("a", []*mcp.Tool{{Name: "x"}})
	c.entries["a"].Value.(*toolListEntry).expiresAt = time.Now().Add(-time.Nanosecond)
	if _, ok := c.get("a"); ok {
		t.Fatal("get returned an expired entry")
	}
	if _, ok := c.entries["a"]; ok {
		t.Error("expired entry kept after a missed get")
	}
}

func TestToolListCachePutSweepsExpiredEntries(t *testing.T) {
	c := newToolListCache(time.Hour)
	c.put("old", nil)
	c.entries["old"].Value.(*toolListEntry).expiresAt = time.Now().Add(-time.Nanosecond)
	c.put("new", nil)
	if _, ok := c.entries["old"]; ok {
		t.Error("put kept an expired entry of another key")
	}
}

func TestToolListCacheEvictsLeastRecentlyUsed(t *testing.T) {
	c := newToolListCache(time.Hour)
	for i := range maxToolListCacheEntries {
		c.put(strconv.Itoa(i), nil)
	}
	// Using entry 0 makes entry 1 the least recently used.
	if _, ok := c.get("0"); !ok {
		t.Fatal("get(0) missed before the cache was full")
	}
	c.put("new", nil)
	if got := c.order.Len(); got != maxToolListCacheEntries {
		t.Errorf("cache holds %d entries, want %d", got, maxToolListCacheEntries)
	}
	if _, ok := c.get("1"); ok {
		t.Error("least recently used entry 1 not evicted")
	}
	for _, key := range []string{"0", "2", "new"} {
		if _, ok := c.get(key); !ok {
			t.Errorf("entry %s evicted, want kept", key)
		}
	}
}

func TestToolListCacheClear(t *testing.T) {
	c := newToolListCache(time.Hour)
	c.put("a", nil)
	c.clear()
	if _, ok := c.get("a"); ok {
		t.Error("get hit after clear")
	}
	c.put("b", nil)
	if _, ok := c.get("b"); ok {
		t.Error("put after clear was cached")
	}
}
