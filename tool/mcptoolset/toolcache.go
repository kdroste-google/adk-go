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
	"container/list"
	"slices"
	"sync"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

// maxToolListCacheEntries caps the cached listings, so a credential provider
// that mints a fresh credential per request cannot grow the cache without
// bound while entries are still unexpired. adk-python uses the same cap
// (tools/mcp_tool/mcp_toolset.py, _MAX_TOOL_LIST_CACHE_ENTRIES).
const maxToolListCacheEntries = 64

// toolListCache keeps tools/list responses per session key for a TTL, least
// recently used first in order, as adk-python's McpToolset does
// (tools/mcp_tool/mcp_toolset.py, _read_tool_list_cache and
// _write_tool_list_cache). A nil *toolListCache caches nothing. It is safe for
// concurrent use.
type toolListCache struct {
	ttl time.Duration

	mu      sync.Mutex
	closed  bool       // set by clear: a closed toolset caches nothing more
	order   *list.List // of *toolListEntry, least recently used at the front
	entries map[string]*list.Element
}

type toolListEntry struct {
	key       string
	tools     []*mcp.Tool
	expiresAt time.Time
}

// newToolListCache returns a cache keeping listings for ttl, or nil when ttl
// is zero.
func newToolListCache(ttl time.Duration) *toolListCache {
	if ttl <= 0 {
		return nil
	}
	return &toolListCache{ttl: ttl, order: list.New(), entries: make(map[string]*list.Element)}
}

// get returns the unexpired listing for key, and marks it most recently used.
func (c *toolListCache) get(key string) ([]*mcp.Tool, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	el, ok := c.entries[key]
	if !ok {
		return nil, false
	}
	entry := el.Value.(*toolListEntry)
	if !time.Now().Before(entry.expiresAt) {
		c.removeLocked(el)
		return nil, false
	}
	c.order.MoveToBack(el)
	return slices.Clone(entry.tools), true
}

// put stores tools as the listing for key. Reads only evict the key they were
// asked for, so put sweeps expired entries first and then evicts the least
// recently used past the cap.
func (c *toolListCache) put(key string, tools []*mcp.Tool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return
	}
	now := time.Now()
	for el := c.order.Front(); el != nil; {
		next := el.Next()
		if !now.Before(el.Value.(*toolListEntry).expiresAt) {
			c.removeLocked(el)
		}
		el = next
	}
	entry := &toolListEntry{key: key, tools: slices.Clone(tools), expiresAt: now.Add(c.ttl)}
	if el, ok := c.entries[key]; ok {
		el.Value = entry
		c.order.MoveToBack(el)
	} else {
		c.entries[key] = c.order.PushBack(entry)
	}
	for c.order.Len() > maxToolListCacheEntries {
		c.removeLocked(c.order.Front())
	}
}

// clear drops every entry, and makes later puts do nothing, so a listing that
// was in flight when the toolset closed is not cached.
func (c *toolListCache) clear() {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.closed = true
	c.order.Init()
	clear(c.entries)
}

func (c *toolListCache) removeLocked(el *list.Element) {
	c.order.Remove(el)
	delete(c.entries, el.Value.(*toolListEntry).key)
}
