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
	"testing"

	"github.com/conduitio/conduit-commons/config"
	"github.com/conduitio/conduit-commons/opencdc"
	"github.com/conduitio/conduit-commons/schema"
	sdk "github.com/conduitio/conduit-processor-sdk"
	sdkschema "github.com/conduitio/conduit-processor-sdk/schema"
	"github.com/matryer/is"
)

func structuredRecord(op opencdc.Operation, after opencdc.StructuredData) opencdc.Record {
	return opencdc.Record{
		Position:  opencdc.Position("pos-1"),
		Operation: op,
		Key:       opencdc.RawData("doc-1"),
		Metadata:  opencdc.Metadata{},
		Payload:   opencdc.Change{After: after},
	}
}

func requireDocumentDelete(t *testing.T, out []sdk.ProcessedRecord) {
	t.Helper()
	is := is.New(t)
	is.Equal(len(out), 1)
	if e, ok := out[0].(sdk.ErrorRecord); ok {
		t.Fatalf("expected one delete for the document, got error record: %v", e.Error)
	}
	sr, ok := out[0].(sdk.SingleRecord)
	is.True(ok)
	is.Equal(sr.Operation, opencdc.OperationDelete)
	is.Equal(sr.Payload.After, nil)
	is.Equal(sr.Position, opencdc.Position("pos-1"))
	is.True(sr.Metadata[MetadataSourceKey] != "")
}

func requireFieldError(t *testing.T, out []sdk.ProcessedRecord) {
	t.Helper()
	is := is.New(t)
	is.Equal(len(out), 1)
	e, ok := out[0].(sdk.ErrorRecord)
	is.True(ok) // must stay an error, never a delete
	var cerr *Error
	is.True(errors.As(e.Error, &cerr))
	is.Equal(cerr.Code, CodeFieldResolution)
}

// A NULL text column (UPDATE content = NULL) is an emptied document: one
// delete, like zero-length text (conduit-processor-ai#8). It used to be an
// error record that stalled the pipeline.
func TestProcessor_NullText_EmitsOneDeleteForTheDocument(t *testing.T) {
	p := newTestProcessor(t, map[string]string{"inputField": ".Payload.After.content"})
	for _, op := range []opencdc.Operation{opencdc.OperationCreate, opencdc.OperationUpdate, opencdc.OperationSnapshot} {
		rec := structuredRecord(op, opencdc.StructuredData{"id": 1, "content": nil})
		requireDocumentDelete(t, p.Process(context.Background(), []opencdc.Record{rec}))
	}
}

// A missing field is not NULL. It is what a misspelt inputField or a dropped
// column looks like; a delete would remove every document's chunks.
func TestProcessor_MissingTextField_StaysAnError(t *testing.T) {
	p := newTestProcessor(t, map[string]string{"inputField": ".Payload.After.content"})
	rec := structuredRecord(opencdc.OperationUpdate, opencdc.StructuredData{"id": 1})
	requireFieldError(t, p.Process(context.Background(), []opencdc.Record{rec}))

	nilAfter := structuredRecord(opencdc.OperationUpdate, nil)
	requireFieldError(t, p.Process(context.Background(), []opencdc.Record{nilAfter}))
}

// A nested inputField cannot be told apart from a missing parent, so a nil
// there stays an error.
func TestProcessor_NullNestedTextField_StaysAnError(t *testing.T) {
	p := newTestProcessor(t, map[string]string{"inputField": ".Payload.After.doc.body"})
	rec := structuredRecord(opencdc.OperationUpdate, opencdc.StructuredData{"doc": map[string]any{"body": nil}})
	requireFieldError(t, p.Process(context.Background(), []opencdc.Record{rec}))
}

func middlewareProcessor(t *testing.T) sdk.Processor {
	t.Helper()
	is := is.New(t)
	p := sdk.ProcessorWithMiddleware(NewProcessor(), sdk.DefaultProcessorMiddleware()...)
	is.NoErr(p.Configure(context.Background(), config.Config{"inputField": ".Payload.After.content"}))
	is.NoErr(p.Open(context.Background()))
	return p
}

func avroRecord(t *testing.T, subject, schemaText string, after opencdc.StructuredData, rawAfter []byte) opencdc.Record {
	t.Helper()
	is := is.New(t)
	sch, err := sdkschema.Create(context.Background(), schema.TypeAvro, subject, []byte(schemaText))
	is.NoErr(err)
	b := rawAfter
	if after != nil {
		b, err = sch.Marshal(after)
		is.NoErr(err)
	}
	rec := opencdc.Record{
		Position:  opencdc.Position("pos-1"),
		Operation: opencdc.OperationUpdate,
		Key:       opencdc.RawData("doc-1"),
		Metadata:  opencdc.Metadata{},
		Payload:   opencdc.Change{After: opencdc.RawData(b)},
	}
	schema.AttachPayloadSchemaToRecord(rec, sch)
	return rec
}

// Through the SDK middleware, with the nullable column a CDC source declares:
// UPDATE content = NULL becomes one delete.
func TestProcessor_NullText_NullableSchema_ThroughMiddleware(t *testing.T) {
	p := middlewareProcessor(t)
	rec := avroRecord(t, "null_text_nullable",
		`{"type":"record","name":"t","fields":[{"name":"id","type":"int"},{"name":"content","type":["null","string"]}]}`,
		opencdc.StructuredData{"id": int32(1), "content": nil}, nil)
	requireDocumentDelete(t, p.Process(context.Background(), []opencdc.Record{rec}))
}

// A nil in a field the schema says is never null is not a NULL the source
// wrote: the Avro decoder produces it from an empty payload. Deleting on it
// would lose data on malformed input, so it stays an error.
func TestProcessor_NilText_NonNullableSchema_StaysAnError(t *testing.T) {
	p := middlewareProcessor(t)
	rec := avroRecord(t, "null_text_strict",
		`{"type":"record","name":"t","fields":[{"name":"content","type":"string"}]}`,
		nil, []byte{})
	requireFieldError(t, p.Process(context.Background(), []opencdc.Record{rec}))
}

func TestAvroFieldNullable(t *testing.T) {
	is := is.New(t)
	sch := []byte(`{"type":"record","name":"t","fields":[
		{"name":"a","type":"string"},
		{"name":"b","type":["null","string"]},
		{"name":"c","type":["string","null"]},
		{"name":"d","type":"null"},
		{"name":"e","type":{"type":"array","items":["null","string"]}}]}`)
	for name, want := range map[string]bool{"a": false, "b": true, "c": true, "d": true, "e": false} {
		got, err := avroFieldNullable(sch, name)
		is.NoErr(err)
		is.Equal(got, want)
	}
	_, err := avroFieldNullable(sch, "missing")
	is.True(err != nil)
	_, err = avroFieldNullable([]byte(`not json`), "a")
	is.True(err != nil)
}
