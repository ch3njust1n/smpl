//! Length-prefixed binary framing codec for `libp2p::request_response`.
//!
//! Uses raw binary serialization for bulk tensor/piece payloads (`Vec<u8>`) with JSON metadata,
//! supporting up to 256 MiB per streamed fragment/piece message with zero base64 bloat.

use crate::messages::{SmplRequest, SmplResponse};
use futures::prelude::*;
use libp2p::request_response;
use std::io;

pub const PROTOCOL_NAME: &str = "/smpl/hgsgd/2.0.0";
const MAX_FRAME_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, Default)]
pub struct SmplRpcCodec;

#[derive(Debug, Clone, Copy, Default)]
pub struct SmplProtocol;

impl AsRef<str> for SmplProtocol {
    fn as_ref(&self) -> &str {
        PROTOCOL_NAME
    }
}

fn pack_request(req: &SmplRequest) -> io::Result<Vec<u8>> {
    // Fast-path stripping large binary payloads out of JSON!
    let (stripped, blob_a, blob_b): (SmplRequest, &[u8], &[u8]) = match req {
        SmplRequest::SubmitUpdate {
            session_id,
            origin_id,
            member_ids,
            fragment_id,
            round_id,
            update_kind,
            tokens,
            version,
            eval_loss,
            lineage_id,
            payload,
            sparta_payload,
        } => (
            SmplRequest::SubmitUpdate {
                session_id: session_id.clone(),
                origin_id: origin_id.clone(),
                member_ids: member_ids.clone(),
                fragment_id: *fragment_id,
                round_id: *round_id,
                update_kind: *update_kind,
                tokens: *tokens,
                version: *version,
                eval_loss: *eval_loss,
                lineage_id: lineage_id.clone(),
                payload: Vec::new(),
                sparta_payload: Vec::new(),
            },
            payload.as_slice(),
            sparta_payload.as_slice(),
        ),
        SmplRequest::SpartaGossip {
            fragment_id,
            round_id,
            tokens,
            payload,
        } => (
            SmplRequest::SpartaGossip {
                fragment_id: *fragment_id,
                round_id: *round_id,
                tokens: *tokens,
                payload: Vec::new(),
            },
            payload.as_slice(),
            &[],
        ),
        other => (other.clone(), &[], &[]),
    };
    let meta = serde_json::to_vec(&stripped).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let mut out = Vec::with_capacity(12 + meta.len() + blob_a.len() + blob_b.len());
    out.extend_from_slice(&(meta.len() as u32).to_le_bytes());
    out.extend_from_slice(&(blob_a.len() as u32).to_le_bytes());
    out.extend_from_slice(&(blob_b.len() as u32).to_le_bytes());
    out.extend_from_slice(&meta);
    out.extend_from_slice(blob_a);
    out.extend_from_slice(blob_b);
    Ok(out)
}

fn unpack_request(buf: &[u8]) -> io::Result<SmplRequest> {
    if buf.len() < 12 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "short request frame"));
    }
    let meta_len = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
    let a_len = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
    let b_len = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
    if 12 + meta_len + a_len + b_len != buf.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "corrupt request lengths"));
    }
    let mut req: SmplRequest =
        serde_json::from_slice(&buf[12..12 + meta_len]).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let a_slice = &buf[12 + meta_len..12 + meta_len + a_len];
    let b_slice = &buf[12 + meta_len + a_len..];
    match &mut req {
        SmplRequest::SubmitUpdate {
            payload,
            sparta_payload,
            ..
        } => {
            *payload = a_slice.to_vec();
            *sparta_payload = b_slice.to_vec();
        }
        SmplRequest::SpartaGossip { payload, .. } => {
            *payload = a_slice.to_vec();
        }
        _ => {}
    }
    Ok(req)
}

fn pack_response(resp: &SmplResponse) -> io::Result<Vec<u8>> {
    let (stripped, blob): (SmplResponse, &[u8]) = match resp {
        SmplResponse::Piece { piece_hash, data } => (
            SmplResponse::Piece {
                piece_hash: piece_hash.clone(),
                data: data.as_ref().map(|_| Vec::new()),
            },
            data.as_deref().unwrap_or(&[]),
        ),
        SmplResponse::FragmentSnapshot {
            fragment_id,
            version,
            payload,
        } => (
            SmplResponse::FragmentSnapshot {
                fragment_id: *fragment_id,
                version: *version,
                payload: payload.as_ref().map(|_| Vec::new()),
            },
            payload.as_deref().unwrap_or(&[]),
        ),
        other => (other.clone(), &[]),
    };
    let meta = serde_json::to_vec(&stripped).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let mut out = Vec::with_capacity(8 + meta.len() + blob.len());
    out.extend_from_slice(&(meta.len() as u32).to_le_bytes());
    out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
    out.extend_from_slice(&meta);
    out.extend_from_slice(blob);
    Ok(out)
}

fn unpack_response(buf: &[u8]) -> io::Result<SmplResponse> {
    if buf.len() < 8 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "short response frame"));
    }
    let meta_len = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
    let blob_len = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
    if 8 + meta_len + blob_len != buf.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "corrupt response lengths"));
    }
    let mut resp: SmplResponse =
        serde_json::from_slice(&buf[8..8 + meta_len]).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let blob = &buf[8 + meta_len..];
    match &mut resp {
        SmplResponse::Piece { data: Some(d), .. } => *d = blob.to_vec(),
        SmplResponse::FragmentSnapshot { payload: Some(p), .. } => *p = blob.to_vec(),
        _ => {}
    }
    Ok(resp)
}

async fn read_len_prefixed<T: AsyncRead + Unpin>(io: &mut T) -> io::Result<Vec<u8>> {
    let mut len_buf = [0u8; 4];
    io.read_exact(&mut len_buf).await?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "frame exceeds 256 MiB limit"));
    }
    let mut data = vec![0u8; len];
    io.read_exact(&mut data).await?;
    Ok(data)
}

async fn write_len_prefixed<T: AsyncWrite + Unpin>(io: &mut T, data: &[u8]) -> io::Result<()> {
    if data.len() > MAX_FRAME_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "frame exceeds 256 MiB limit"));
    }
    io.write_all(&(data.len() as u32).to_le_bytes()).await?;
    io.write_all(data).await?;
    io.flush().await
}

#[async_trait::async_trait]
impl request_response::Codec for SmplRpcCodec {
    type Protocol = SmplProtocol;
    type Request = SmplRequest;
    type Response = SmplResponse;

    async fn read_request<T>(&mut self, _: &Self::Protocol, io: &mut T) -> io::Result<Self::Request>
    where
        T: AsyncRead + Unpin + Send,
    {
        let raw = read_len_prefixed(io).await?;
        unpack_request(&raw)
    }

    async fn read_response<T>(&mut self, _: &Self::Protocol, io: &mut T) -> io::Result<Self::Response>
    where
        T: AsyncRead + Unpin + Send,
    {
        let raw = read_len_prefixed(io).await?;
        unpack_response(&raw)
    }

    async fn write_request<T>(&mut self, _: &Self::Protocol, io: &mut T, req: Self::Request) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        let raw = pack_request(&req)?;
        write_len_prefixed(io, &raw).await
    }

    async fn write_response<T>(&mut self, _: &Self::Protocol, io: &mut T, res: Self::Response) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        let raw = pack_response(&res)?;
        write_len_prefixed(io, &raw).await
    }
}
