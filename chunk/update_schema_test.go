// Copyright © 2026 Meroxa, Inc.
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

package chunk

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/conduitio/conduit-commons/config"
	"github.com/conduitio/conduit-commons/opencdc"
	"github.com/conduitio/conduit-commons/schema"
	sdk "github.com/conduitio/conduit-processor-sdk"
	sdkschema "github.com/conduitio/conduit-processor-sdk/schema"
	"github.com/matryer/is"
)

// TestProcessor_UpdateWithSchema_ThroughMiddleware reproduces
// ConduitIO/conduit#3758: a CDC update (structured Before and After, both
// encoded with the source's Avro schema) run through ai.chunk wrapped in the
// SDK's default middleware, as `sdk.Run` does for the standalone build.
// ai.chunk adds a "text" field to After; a Before carried over from the source
// row has no "text", so the one schema the encode middleware infers for the
// chunk payload cannot encode Before ("avro: missing required field text"),
// every chunk becomes an error record and the pipeline stops on the first
// edit of any source row. Behind that, the chunk records kept the source
// row's key schema metadata while their key became the raw chunk id, so the
// destination's decode middleware failed on (or mis-decoded) the key.
func TestProcessor_UpdateWithSchema_ThroughMiddleware(t *testing.T) {
	ctx := context.Background()
	is := is.New(t)

	p := sdk.ProcessorWithMiddleware(NewProcessor(), sdk.DefaultProcessorMiddleware()...)
	is.NoErr(p.Configure(ctx, config.Config{
		"inputField": ".Payload.After.content",
		"chunkSize":  "10",
		"overlap":    "0",
	}))
	is.NoErr(p.Open(ctx))

	src, err := sdkschema.Create(ctx, schema.TypeAvro, "my_table_payload", []byte(
		`{"type":"record","name":"my_table","fields":[{"name":"id","type":"int"},{"name":"content","type":"string"}]}`))
	is.NoErr(err)
	before, err := src.Marshal(opencdc.StructuredData{"id": int32(1), "content": strings.Repeat("a", 25)})
	is.NoErr(err)
	after, err := src.Marshal(opencdc.StructuredData{"id": int32(1), "content": strings.Repeat("b", 15)})
	is.NoErr(err)

	rec := opencdc.Record{
		Position:  opencdc.Position("pos-1"),
		Operation: opencdc.OperationUpdate,
		Key:       opencdc.StructuredData{"id": int32(1)},
		Metadata:  opencdc.Metadata{},
		Payload:   opencdc.Change{Before: opencdc.RawData(before), After: opencdc.RawData(after)},
	}
	schema.AttachPayloadSchemaToRecord(rec, src)
	keySch, err := sdkschema.Create(ctx, schema.TypeAvro, "my_table_key", []byte(
		`{"type":"record","name":"my_table_key","fields":[{"name":"id","type":["null","int"]}]}`))
	is.NoErr(err)
	keyBytes, err := keySch.Marshal(opencdc.StructuredData{"id": int32(1)})
	is.NoErr(err)
	rec.Key = opencdc.RawData(keyBytes)
	schema.AttachKeySchemaToRecord(rec, keySch)

	out := p.Process(ctx, []opencdc.Record{rec})
	is.Equal(len(out), 1)
	if e, ok := out[0].(sdk.ErrorRecord); ok {
		t.Fatalf("update record failed in the schema middleware: %v", e.Error)
	}
	mr, ok := out[0].(sdk.MultiRecord)
	is.True(ok)
	is.Equal(len(mr), 2) // 15 runes at chunkSize 10, no overlap
	for _, c := range mr {
		is.Equal(c.Operation, opencdc.OperationUpdate)
		is.Equal(c.Payload.Before, nil) // a chunk record describes a chunk, not the old source row

		// The chunk key is the raw chunk id. A key schema left over from the
		// source row would make the destination decode "<source key>:<n>" with
		// the source's Avro key schema: an error, or a silently wrong key.
		_, err := c.Metadata.GetKeySchemaSubject()
		is.True(errors.Is(err, opencdc.ErrMetadataFieldNotFound))
		_, err = c.Metadata.GetKeySchemaVersion()
		is.True(errors.Is(err, opencdc.ErrMetadataFieldNotFound))
	}
}

// TestProcessor_UpdateToEmptyText_ThroughMiddleware: a CDC update that empties
// the document comes out of the SDK's middleware as one delete carrying the
// source key, which the vector destination turns into "delete every chunk of
// this row" (conduit-processor-ai#8). Before this, the record was filtered and
// the document's old chunks stayed in the vector store.
func TestProcessor_UpdateToEmptyText_ThroughMiddleware(t *testing.T) {
	ctx := context.Background()
	is := is.New(t)

	p := sdk.ProcessorWithMiddleware(NewProcessor(), sdk.DefaultProcessorMiddleware()...)
	is.NoErr(p.Configure(ctx, config.Config{"inputField": ".Payload.After.content"}))
	is.NoErr(p.Open(ctx))

	src, err := sdkschema.Create(ctx, schema.TypeAvro, "emptied_payload", []byte(
		`{"type":"record","name":"emptied","fields":[{"name":"id","type":"int"},{"name":"content","type":"string"}]}`))
	is.NoErr(err)
	before, err := src.Marshal(opencdc.StructuredData{"id": int32(1), "content": "some text"})
	is.NoErr(err)
	after, err := src.Marshal(opencdc.StructuredData{"id": int32(1), "content": ""})
	is.NoErr(err)

	rec := opencdc.Record{
		Position:  opencdc.Position("pos-1"),
		Operation: opencdc.OperationUpdate,
		Key:       opencdc.StructuredData{"id": int32(1)},
		Metadata:  opencdc.Metadata{},
		Payload:   opencdc.Change{Before: opencdc.RawData(before), After: opencdc.RawData(after)},
	}
	schema.AttachPayloadSchemaToRecord(rec, src)

	out := p.Process(ctx, []opencdc.Record{rec})
	is.Equal(len(out), 1)
	if e, ok := out[0].(sdk.ErrorRecord); ok {
		t.Fatalf("emptied update failed: %v", e.Error)
	}
	sr, ok := out[0].(sdk.SingleRecord)
	is.True(ok)
	is.Equal(sr.Operation, opencdc.OperationDelete)
	is.Equal(sr.Payload.After, nil)
	is.Equal(sr.Metadata[MetadataSourceKey], `{"id":1}`)
}
